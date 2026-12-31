"""lora_queue.py with a fake trainer: no GPU, no torch, a few seconds."""

import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "lora_queue.py"

FAKE = r'''
import json, os, sys, time
from pathlib import Path
cmd, args = sys.argv[1], sys.argv[2:]
val = lambda k: args[args.index(k) + 1] if k in args else None
out = Path(val("--out"))
job = os.environ["LORA_QUEUE_JOB"]
rec = {"cmd": cmd, "job": job, "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "t0": time.time(), "argv": args}
time.sleep(float(os.environ.get("FAKE_SLEEP", "0.3")))
if cmd == "train" and job in os.environ.get("FAKE_FAIL", "").split(","):
    sys.exit(3)
if cmd == "train":
    out.mkdir(parents=True, exist_ok=True)
    (out / "lora.safetensors").write_bytes(b"fake")
else:
    out.write_text("fake")
rec["t1"] = time.time()
with open(os.environ["FAKE_RECORD"], "a") as fh:
    fh.write(json.dumps(rec) + "\n")
'''


def setup(tmp, n=7, extra=None):
    fake = tmp / "fake_trainer.py"
    fake.write_text(FAKE)
    q = tmp / "queue.jsonl"
    lines = ["# test queue", ""]
    for i in range(n):
        j = {"name": f"job{i}", "data": f"data/job{i}", "trigger": f"style {i}", "steps": 100 + i}
        j.update((extra or {}).get(i, {}))
        lines.append(json.dumps(j))
    q.write_text("\n".join(lines) + "\n")
    return fake, q


def cmd(tmp, fake, q, *more):
    return [sys.executable, str(QUEUE), "--queue", str(q), "--out", str(tmp / "runs"),
            "--trainer-cmd", f"{sys.executable} {fake}", "--model", "", "--compile-cache", "",
            "--stagger", "0", "--poll", "0.05", "--beat", "0.2", "--kill-grace", "2", *more]


def env(tmp, **kw):
    e = dict(os.environ, FAKE_RECORD=str(tmp / "record.jsonl"))
    e.pop("RUNPOD_POD_ID", None)
    e.pop("RUNPOD_API_KEY", None)
    e.update({k: str(v) for k, v in kw.items()})
    return e


def records(tmp):
    p = tmp / "record.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def trains(tmp):
    return [r["job"] for r in records(tmp) if r["cmd"] == "train"]


def test_two_gpus_two_jobs_each(tmp_path):
    fake, q = setup(tmp_path, 7, {0: {"sheet_prompts": ["a.txt", "b.txt"], "leak_data": "held"}})
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0,1", "--jobs-per-gpu", "2"), env=env(tmp_path),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    t = trains(tmp_path)
    assert sorted(t) == [f"job{i}" for i in range(7)]          # each once
    runs = tmp_path / "runs"
    for i in range(7):
        assert (runs / f"job{i}" / "DONE").exists()
    steps = [r["cmd"] for r in records(tmp_path) if r["job"] == "job0"]
    assert steps == ["train", "sheet", "sheet", "leak"]
    assert (runs / "job0" / "sheet_a.png").exists() and (runs / "job0" / "leak.json").exists()
    # never more than 2 jobs at once on a GPU, and both GPUs used
    recs = [x for x in records(tmp_path) if x["cmd"] == "train"]
    assert {x["gpu"] for x in recs} == {"0", "1"}
    for x in recs:
        overlap = [y for y in recs if y["gpu"] == x["gpu"] and y["t0"] <= x["t0"] < y["t1"]]
        assert len(overlap) <= 2
    tr = next(x for x in recs if x["job"] == "job3")
    assert tr["argv"][tr["argv"].index("--steps") + 1] == "103"
    log = (runs / "progress.log").read_text()
    assert log.count(" DONE ") == 7 and "end (done): 7/7 done" in log
    assert json.loads((runs / ".queue" / "claims.json").read_text())["claims"] == {}


def test_two_processes_share_a_folder(tmp_path):
    fake, q = setup(tmp_path, 7)
    procs = [subprocess.Popen(cmd(tmp_path, fake, q, "--gpus", g, "--jobs-per-gpu", "2"), env=env(tmp_path),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for g in ("0", "1")]
    for p in procs:
        assert p.wait(60) == 0
    assert sorted(trains(tmp_path)) == [f"job{i}" for i in range(7)]


def test_ctrl_c_then_resume(tmp_path):
    fake, q = setup(tmp_path, 7)
    e = env(tmp_path, FAKE_SLEEP=0.6)
    p = subprocess.Popen(cmd(tmp_path, fake, q, "--gpus", "0,1", "--jobs-per-gpu", "1"), env=e,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    runs = tmp_path / "runs"
    t0 = time.time()
    while len(list(runs.glob("*/DONE"))) < 2 and time.time() - t0 < 30:
        time.sleep(0.05)
    p.send_signal(signal.SIGINT)
    assert p.wait(30) == 130
    first = trains(tmp_path)
    done = {d.parent.name for d in runs.glob("*/DONE")}
    assert 2 <= len(done) < 7
    assert json.loads((runs / ".queue" / "claims.json").read_text())["claims"] == {}   # released
    assert "INTERRUPTED, back in the queue" in (runs / "progress.log").read_text()
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0,1", "--jobs-per-gpu", "2"), env=env(tmp_path),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    t = trains(tmp_path)
    assert set(t) == {f"job{i}" for i in range(7)}
    for name in done:
        assert t.count(name) == 1                                  # finished jobs were not rerun
    assert len(t) == len(first) + (7 - len(done))


def test_failure_cap_and_on_done(tmp_path):
    fake, q = setup(tmp_path, 7)
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0", "--max-failures", "2",
                           "--on-done", f"echo $LORA_QUEUE_REASON > {tmp_path}/reason"),
                       env=env(tmp_path, FAKE_FAIL="job1,job2"), capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert trains(tmp_path) == ["job0"]                            # failed trains record nothing
    log = (tmp_path / "runs" / "progress.log").read_text()
    assert log.count("FAILED") == 2 and "job3 START" not in log
    assert (tmp_path / "reason").read_text().strip() == "failures"
    # a rerun retries the failures (and they fail again here, so the cap stops it again)
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0", "--max-failures", "2", "--no-retry-failed"),
                       env=env(tmp_path), capture_output=True, text=True, timeout=60)
    assert sorted(trains(tmp_path)) == ["job0"] + [f"job{i}" for i in range(3, 7)]   # failed ones skipped


def test_deadline(tmp_path):
    fake, q = setup(tmp_path, 7)
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0,1", "--deadline", "1s",
                           "--on-done", f"echo $LORA_QUEUE_REASON > {tmp_path}/reason"),
                       env=env(tmp_path, FAKE_SLEEP=1.5), capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert len(trains(tmp_path)) == 2                              # the first job on each GPU finishes
    assert (tmp_path / "reason").read_text().strip() == "deadline"


def test_timeout(tmp_path):
    fake, q = setup(tmp_path, 2, {0: {"timeout": 0.01}})
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0"), env=env(tmp_path, FAKE_SLEEP=2),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert "job0 FAILED (timeout" in (tmp_path / "runs" / "progress.log").read_text()
    assert trains(tmp_path) == ["job1"]


def test_dry_run(tmp_path):
    fake, q = setup(tmp_path, 7)
    (tmp_path / "runs" / "job2").mkdir(parents=True)
    (tmp_path / "runs" / "job2" / "lora.safetensors").write_text("x")
    (tmp_path / "runs" / "job2" / "DONE").write_text("x")
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0,1", "--jobs-per-gpu", "2", "--dry-run"),
                       env=env(tmp_path), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "7 jobs, 6 to run on 4 slots" in out and "done     job2" in out
    order = [ln.split()[1:3] for ln in out.splitlines() if ln.strip()[:1].isdigit() and "." in ln.split()[0]]
    assert order[:4] == [["gpu0.0", "job0"], ["gpu1.0", "job1"], ["gpu0.1", "job3"], ["gpu1.1", "job4"]]
    assert order[4] == ["next", "free"]
    assert not records(tmp_path)


def stub_ctl(tmp, rc=0):
    s = tmp / "runpodctl"
    s.write_text(f"#!/bin/sh\necho \"$@\" >> {tmp}/ctl.log\nexit {rc}\n")
    s.chmod(0o755)
    return s


def test_pod_terminate_falls_back_to_stop_when_copy_out_fails(tmp_path):
    fake, q = setup(tmp_path, 2)
    ctl = stub_ctl(tmp_path)
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0", "--pod-at-end", "terminate", "--copy-out", "exit 1"),
                       env=env(tmp_path, RUNPOD_POD_ID="pod123", RUNPODCTL=ctl), capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0
    assert "WARNING: --pod-at-end terminate" in r.stderr
    assert (tmp_path / "ctl.log").read_text().splitlines() == ["pod stop pod123"]
    log = (tmp_path / "runs" / "progress.log").read_text()
    assert "copy-out failed: stopping the pod instead" in log and "pod stop pod123 (done)" in log


def test_pod_terminate_after_copy_out_and_legacy_ctl(tmp_path):
    fake, q = setup(tmp_path, 1)
    s = tmp_path / "runpodctl"   # new syntax fails, legacy works
    s.write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path}/ctl.log\n[ \"$1\" = remove ]\n")
    s.chmod(0o755)
    r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0", "--pod-at-end", "terminate",
                           "--copy-out", f"touch {tmp_path}/copied"),
                       env=env(tmp_path, RUNPOD_POD_ID="pod9", RUNPODCTL=s), capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0 and (tmp_path / "copied").exists()
    assert (tmp_path / "ctl.log").read_text().splitlines() == ["pod delete pod9", "remove pod pod9"]


def test_pod_stop_on_failure_cap_via_graphql(tmp_path):
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = b'{"data": {"podStop": {"id": "podX", "desiredStatus": "EXITED"}}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        fake, q = setup(tmp_path, 3)
        r = subprocess.run(cmd(tmp_path, fake, q, "--gpus", "0", "--max-failures", "1", "--pod-at-end", "stop"),
                           env=env(tmp_path, FAKE_FAIL="job0", RUNPOD_POD_ID="podX", RUNPOD_API_KEY="sekrit-key",
                                   RUNPODCTL=str(tmp_path / "missing"),
                                   RUNPOD_GRAPHQL_URL=f"http://127.0.0.1:{srv.server_port}/graphql"),
                           capture_output=True, text=True, timeout=60)
    finally:
        srv.shutdown()
    assert len(seen) == 1
    path, body = seen[0]
    assert "api_key=sekrit-key" in path and 'podStop(input: {podId: "podX"})' in body["query"]
    log = (tmp_path / "runs" / "progress.log").read_text()
    assert "pod stop podX (failures)" in log and "via GraphQL API: ok" in log
    assert "sekrit" not in r.stdout + r.stderr + log
