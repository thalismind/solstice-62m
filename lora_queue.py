#!/usr/bin/env python3
"""Train a queue of LoRAs with train_lora.py, spread across N GPUs with M jobs on each.

Usage:
    python lora_queue.py --queue loras.jsonl --out runs --gpus 0,1 --jobs-per-gpu 2
    python lora_queue.py --queue loras.jsonl --out runs --dry-run          # print the plan only

Queue file: JSON Lines, one LoRA per line. Blank lines and lines starting with # are skipped.

    {"name": "ghost", "data": "data/ghost", "trigger": "spectral style", "steps": 2000}
    {"name": "knight", "data": "data/knight", "trigger": "sir aldric", "rank": 32,
     "args": ["--blocks", "all+pix", "--compile", "reduce-overhead"],
     "sheet_prompts": ["prompts/knight.txt", "prompts/untriggered.txt"], "leak_data": "data/held-out"}

    name           required; letters, digits, . _ -; the job's folder is OUT/NAME
    data           required; train_lora.py train --data (folder or pack)
    trigger        optional; train_lora.py train --trigger
    steps, rank    optional; --steps / --rank
    args           optional; more train_lora.py train arguments, a list (["--lr", "5e-5"]) or a string
    sheet_prompts  optional; one prompt file or a list of them: one sheet per file, OUT/NAME/sheet_<file stem>.png
    sheet_args     optional; more train_lora.py sheet arguments
    leak_data      optional; held-out captioned sprites: train_lora.py leak, written to OUT/NAME/leak.json
    leak_args      optional; more train_lora.py leak arguments
    timeout        optional; this job's time limit in minutes (overrides --timeout)

Each job runs train, then its sheets, then its leak check, with every command's output in OUT/NAME/queue.log.
A job is done when OUT/NAME/lora.safetensors and OUT/NAME/DONE both exist; rerunning the queue skips done jobs and
retries interrupted or failed ones from the start. OUT/progress.log gets one line per event (UTC).

Jobs are claimed under an fcntl lock on OUT/.queue/lock (state in OUT/.queue/claims.json), so no job runs twice, even
with two queue processes on two machines sharing OUT (the shared file system must support POSIX locks; NFS does).
A claim whose owner stopped updating it for --stale-after seconds (a crashed machine) goes back to the queue.

Needs only the Python standard library, plus whatever train_lora.py needs for the real work.
"""

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).absolute().parent
# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
JOB_KEYS = {"name", "data", "trigger", "steps", "rank", "args", "sheet_prompts", "sheet_args", "leak_data",
            "leak_args", "timeout"}
FINAL = "lora.safetensors"
DONE = "DONE"
HOST = socket.gethostname()
RUNPOD_GRAPHQL = "https://api.runpod.io/graphql"


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def stamp():
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_deadline(text, now=None):
    """'6h', '90m', '45s', '1h30m' from now, or an ISO time (UTC if no zone given) -> aware datetime."""
    now = now or utc_now()
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text.strip())
    if m and any(m.groups()):
        h, mi, s = (int(x or 0) for x in m.groups())
        return now + dt.timedelta(hours=h, minutes=mi, seconds=s)
    t = dt.datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def as_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        return shlex.split(v)
    return [str(x) for x in v]


def load_queue(path):
    jobs, seen = [], set()
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path}:{i}: not valid JSON: {e}")
        if not isinstance(j, dict):
            raise SystemExit(f"{path}:{i}: each line must be a JSON object")
        bad = set(j) - JOB_KEYS
        if bad:
            raise SystemExit(f"{path}:{i}: unknown keys {sorted(bad)} (known: {sorted(JOB_KEYS)})")
        for k in ("name", "data"):
            if not j.get(k):
                raise SystemExit(f"{path}:{i}: '{k}' is required")
        if not NAME_RE.match(j["name"]):
            raise SystemExit(f"{path}:{i}: name {j['name']!r} may hold only letters, digits, . _ -")
        if j["name"] in seen:
            raise SystemExit(f"{path}:{i}: name {j['name']!r} appears twice")
        seen.add(j["name"])
        sp = j.get("sheet_prompts")
        j["sheet_prompts"] = [sp] if isinstance(sp, str) else list(sp or [])
        jobs.append(j)
    return jobs


def visible_gpus():
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None and env.strip():
        return [g.strip() for g in env.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30, check=True).stdout
        return [g.strip() for g in out.splitlines() if g.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def slot_names(gpus, per_gpu):
    """Slots in start order: the first job on every GPU, then the second on every GPU, and so on."""
    return [(g, k) for k in range(per_gpu) for g in gpus]


def job_dir(out, job):
    return Path(out) / job["name"]


def is_done(out, job):
    d = job_dir(out, job)
    return (d / FINAL).is_file() and (d / DONE).is_file()


class State:
    """claims.json under an exclusive fcntl lock: {"claims": {name: {...}}, "failed": {name: {...}}}."""

    def __init__(self, qdir, stale_after):
        self.qdir = Path(qdir)
        self.lock_path = self.qdir / "lock"
        self.path = self.qdir / "claims.json"
        self.stale_after = stale_after
        self.mutex = threading.Lock()  # fcntl locks are per process; this serializes our own threads

    @contextmanager
    def locked(self):
        self.qdir.mkdir(parents=True, exist_ok=True)
        with self.mutex, open(self.lock_path, "a+") as fh:
            fcntl.lockf(fh, fcntl.LOCK_EX)
            try:
                data = json.loads(self.path.read_text()) if self.path.exists() and self.path.stat().st_size else {}
                data.setdefault("claims", {})
                data.setdefault("failed", {})
                yield data
                tmp = self.path.with_name(f"claims.json.{HOST}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
                os.replace(tmp, self.path)
            finally:
                fcntl.lockf(fh, fcntl.LOCK_UN)

    def stale(self, claim, now):
        if claim.get("host") == HOST and claim.get("pid") != os.getpid():
            try:
                os.kill(int(claim["pid"]), 0)
            except (ProcessLookupError, ValueError, TypeError):
                return True  # its process on this machine is gone
            except PermissionError:
                pass
        return now - float(claim.get("beat", 0)) > self.stale_after


def log_line(path, text):
    with open(path, "a") as fh:
        fh.write(f"{stamp()} {text}\n")
        fh.flush()
        os.fsync(fh.fileno())


class Queue:
    def __init__(self, a, jobs, gpus):
        self.a, self.jobs, self.gpus = a, jobs, gpus
        self.out = Path(a.out)
        self.state = State(self.out / ".queue", a.stale_after)
        self.progress = self.out / "progress.log"
        self.trainer = shlex.split(a.trainer_cmd) if a.trainer_cmd else [sys.executable, str(HERE / "train_lora.py")]
        self.deadline = parse_deadline(a.deadline) if a.deadline else None
        self.stop = threading.Event()      # Ctrl-C / SIGTERM: kill children, release claims
        self.no_new = threading.Event()    # failure cap or deadline: let running jobs finish
        self.no_new_reason = ""
        self.no_new_code = ""              # failures | deadline
        self.failures = 0
        self.lock = threading.Lock()
        self.procs = {}                    # slot -> Popen
        self.held = {}                     # slot -> job name
        self.token = f"{HOST}:{os.getpid()}:{int(time.time())}"
        self.env = dict(os.environ)
        if a.compile_cache:
            self.env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(a.compile_cache).resolve()))

    # ---- bookkeeping ----
    def log(self, slot, text):
        tag = f"gpu{slot[0]}.{slot[1]}" if slot else "queue"
        log_line(self.progress, f"{tag} {text}")
        print(f"{stamp()} {tag} {text}", flush=True)

    def set_no_new(self, code, reason):
        with self.lock:
            if not self.no_new.is_set():
                self.no_new_code, self.no_new_reason = code, reason
                self.no_new.set()
                self.log(None, f"no new jobs: {reason}")

    def claim(self, slot):
        """Next job nobody has done, claimed or (in this run) failed -> job, or None when nothing is left."""
        now = time.time()
        with self.state.locked() as st:
            for job in self.jobs:
                n = job["name"]
                if is_done(self.out, job):
                    continue
                c = st["claims"].get(n)
                if c and not self.state.stale(c, now):
                    continue
                if n in st["failed"]:
                    continue
                if c:
                    self.log(slot, f"{n} RECLAIM stale claim from {c.get('host')}:{c.get('pid')}")
                st["claims"][n] = {"host": HOST, "pid": os.getpid(), "slot": f"{slot[0]}.{slot[1]}",
                                   "time": stamp(), "beat": now, "token": self.token}
                with self.lock:
                    self.held[slot] = n
                return job
        return None

    def pending_elsewhere(self):
        """Jobs not done and claimed by another process (we wait for them only to run --on-done once at the end)."""
        now = time.time()
        with self.state.locked() as st:
            return [n for n, c in st["claims"].items()
                    if c.get("token") != self.token and not self.state.stale(c, now)
                    and not is_done(self.out, {"name": n})]

    def release(self, slot, name, failed=None):
        with self.state.locked() as st:
            c = st["claims"].get(name)
            if c and c.get("token") == self.token:
                del st["claims"][name]
            if failed:
                st["failed"][name] = {"host": HOST, "time": stamp(), "why": failed}
        with self.lock:
            self.held.pop(slot, None)

    def heartbeat(self):
        while not self._hb_stop.wait(self.a.beat):
            with self.lock:
                names = set(self.held.values())
            if not names:
                continue
            with self.state.locked() as st:
                for n in names:
                    c = st["claims"].get(n)
                    if c and c.get("token") == self.token:
                        c["beat"] = time.time()

    # ---- running ----
    def commands(self, job):
        d = job_dir(self.out, job)
        model = ["--model", self.a.model] if self.a.model else []
        train = self.trainer + ["train", *model, "--data", job["data"], "--out", str(d)]
        if job.get("trigger"):
            train += ["--trigger", job["trigger"]]
        if job.get("steps") is not None:
            train += ["--steps", str(job["steps"])]
        if job.get("rank") is not None:
            train += ["--rank", str(job["rank"])]
        train += as_list(self.a.train_args) + as_list(job.get("args"))
        cmds = [("train", train)]
        for pf in job["sheet_prompts"]:
            cmds.append((f"sheet {Path(pf).stem}", self.trainer + [
                "sheet", *model, "--lora", str(d / FINAL), "--prompts", pf,
                "--out", str(d / f"sheet_{Path(pf).stem}.png")] + as_list(job.get("sheet_args"))))
        if job.get("leak_data"):
            cmds.append(("leak", self.trainer + [
                "leak", *model, "--lora", str(d / FINAL), "--data", job["leak_data"],
                "--out", str(d / "leak.json")] + as_list(job.get("leak_args"))))
        return cmds

    def kill(self, p):
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(self.a.kill_grace)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        except ProcessLookupError:
            pass

    def run_job(self, slot, job):
        """-> None on success, else the reason it failed ('interrupted' for Ctrl-C)."""
        d = job_dir(self.out, job)
        d.mkdir(parents=True, exist_ok=True)
        (d / DONE).unlink(missing_ok=True)
        minutes = job.get("timeout", self.a.timeout)
        limit = time.time() + float(minutes) * 60 if minutes else None
        env = dict(self.env, CUDA_VISIBLE_DEVICES=str(slot[0]), LORA_QUEUE_JOB=job["name"])
        with open(d / "queue.log", "a") as lf:
            for step, cmd in self.commands(job):
                self.log(slot, f"{job['name']} START {step}")
                lf.write(f"\n{stamp()} === {step}: {shlex.join(cmd)}\n")
                lf.flush()
                p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=self.a.workdir,
                                     start_new_session=True)  # own group: a terminal Ctrl-C reaches only us
                with self.lock:
                    self.procs[slot] = p
                t0, why = time.time(), None
                while p.poll() is None:
                    if self.stop.is_set():
                        why = "interrupted"
                    elif limit and time.time() > limit:
                        why = f"timeout after {minutes} min"
                    if why:
                        self.kill(p)
                        break
                    time.sleep(self.a.poll)
                with self.lock:
                    self.procs.pop(slot, None)
                lf.write(f"{stamp()} === {step}: exit {p.returncode} after {time.time() - t0:.0f} s\n")
                lf.flush()
                if why:
                    return why
                if p.returncode != 0:
                    return f"{step} exited {p.returncode}"
                if step == "train" and not (d / FINAL).is_file():
                    return f"train wrote no {FINAL}"
        (d / DONE).write_text(f"{stamp()} {HOST}\n")
        return None

    def worker(self, slot):
        while not (self.stop.is_set() or self.no_new.is_set()):
            if self.deadline and utc_now() >= self.deadline:
                self.set_no_new("deadline", f"deadline {self.deadline:%Y-%m-%dT%H:%M:%SZ} passed")
                break
            job = self.claim(slot)
            if job is None:
                return
            t0 = time.time()
            why = self.run_job(slot, job)
            mins = (time.time() - t0) / 60
            if why is None:
                self.release(slot, job["name"])
                self.log(slot, f"{job['name']} DONE {mins:.1f} min")
            elif why == "interrupted":
                self.release(slot, job["name"])
                self.log(slot, f"{job['name']} INTERRUPTED, back in the queue")
            else:
                self.release(slot, job["name"], failed=why)
                self.log(slot, f"{job['name']} FAILED ({why}) {mins:.1f} min; log {job_dir(self.out, job)}/queue.log")
                with self.lock:
                    self.failures += 1
                    hit = self.a.max_failures and self.failures >= self.a.max_failures
                if hit:
                    self.set_no_new("failures", f"{self.failures} failed jobs (--max-failures {self.a.max_failures})")

    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        if self.env.get("TORCHINDUCTOR_CACHE_DIR"):
            Path(self.env["TORCHINDUCTOR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
        if self.a.retry_failed:
            with self.state.locked() as st:
                if st["failed"]:
                    self.log(None, f"retrying earlier failures: {', '.join(sorted(st['failed']))}")
                st["failed"] = {}
        slots = slot_names(self.gpus, self.a.jobs_per_gpu)
        done = sum(is_done(self.out, j) for j in self.jobs)
        self.log(None, f"start {self.token}: {len(self.jobs)} jobs ({done} done), GPUs {','.join(self.gpus)} x "
                       f"{self.a.jobs_per_gpu} = {len(slots)} slots")
        self._hb_stop = threading.Event()
        hb = threading.Thread(target=self.heartbeat, daemon=True)
        hb.start()
        threads = []
        for s in slots:
            t = threading.Thread(target=self.worker, args=(s,), daemon=True)
            t.start()
            threads.append(t)
            time.sleep(self.a.stagger)
        while any(t.is_alive() for t in threads):
            time.sleep(0.2)
        # another process may still hold jobs: wait for it so --on-done/--pod-at-end run once the queue is empty
        if not (self.stop.is_set() or self.no_new.is_set()) and (self.a.on_done or self.a.pod_at_end != "none"):
            while not self.stop.is_set():
                others = self.pending_elsewhere()
                if not others:
                    break
                self.log(None, f"waiting for jobs run elsewhere: {', '.join(others)}")
                self.stop.wait(max(self.a.beat, 1))
        self._hb_stop.set()
        left = [j["name"] for j in self.jobs if not is_done(self.out, j)]
        if self.stop.is_set():
            reason = "interrupted"
        elif self.no_new.is_set():
            reason = self.no_new_code
        else:
            reason = "done"
        self.log(None, f"end ({reason}): {len(self.jobs) - len(left)}/{len(self.jobs)} done, {self.failures} failed"
                       f" this run" + (f"; not done: {', '.join(left)}" if left else ""))
        if reason != "interrupted":
            self.finish(reason)
        return 0 if not left else (130 if reason == "interrupted" else 1)

    # ---- end of queue ----
    def finish(self, reason):
        env = dict(self.env, LORA_QUEUE_REASON=reason)
        if self.a.on_done:
            rc = subprocess.run(self.a.on_done, shell=True, env=env, cwd=self.a.workdir).returncode
            self.log(None, f"--on-done exited {rc}")
        action = self.a.pod_at_end
        if action == "none":
            return
        if self.a.copy_out:
            self.log(None, "--copy-out start")
            rc = subprocess.run(self.a.copy_out, shell=True, env=env, cwd=self.a.workdir).returncode
            self.log(None, f"--copy-out exited {rc}")
            if rc != 0 and action == "terminate":
                action = "stop"
                self.log(None, "copy-out failed: stopping the pod instead of terminating it, so the outputs survive")
        pod = os.environ.get("RUNPOD_POD_ID", "")
        if not pod:
            self.log(None, f"--pod-at-end {action}: RUNPOD_POD_ID is not set, nothing to {action}")
            return
        self.log(None, f"pod {action} {pod} ({reason}); this is the last line")
        sys.stdout.flush()
        sys.stderr.flush()
        ok, how = pod_action(action, pod)
        # usually never reached on a real pod; harmless if it is
        try:
            log_line(self.progress, f"queue pod {action} via {how}: {'ok' if ok else 'FAILED'}")
        except OSError:
            pass
        print(f"pod {action} via {how}: {'ok' if ok else 'FAILED'}", flush=True)

    def interrupt(self, signum, frame):
        if self.stop.is_set():
            return
        self.stop.set()
        self.log(None, f"signal {signum}: stopping, running jobs go back to the queue")


def pod_action(action, pod):
    """Stop or terminate a RunPod pod: runpodctl if present, else the GraphQL API with RUNPOD_API_KEY.
    -> (ok, how). The API key is never printed or put on a command line."""
    ctl = os.environ.get("RUNPODCTL", "runpodctl")
    tries = {"stop": [["pod", "stop", pod], ["stop", "pod", pod]],
             "terminate": [["pod", "delete", pod], ["remove", "pod", pod]]}[action]
    for args in tries:
        try:
            r = subprocess.run([ctl, *args], capture_output=True, text=True, timeout=120)
        except FileNotFoundError:
            break
        except subprocess.SubprocessError:
            continue
        if r.returncode == 0:
            return True, f"{Path(ctl).name} {' '.join(args)}"
    key = os.environ.get("RUNPOD_API_KEY", "")
    if not key:
        return False, "no working runpodctl and no RUNPOD_API_KEY"
    pid = json.dumps(pod)
    query = (f"mutation {{ podStop(input: {{podId: {pid}}}) {{ id desiredStatus }} }}" if action == "stop"
             else f"mutation {{ podTerminate(input: {{podId: {pid}}}) }}")
    url = os.environ.get("RUNPOD_GRAPHQL_URL", RUNPOD_GRAPHQL) + "?" + urllib.parse.urlencode({"api_key": key})
    req = urllib.request.Request(url, data=json.dumps({"query": query}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read() or b"{}")
        return not body.get("errors"), "GraphQL API"
    except Exception as e:  # noqa: BLE001 - report the kind only: the URL holds the key
        return False, f"GraphQL API ({type(e).__name__})"


def dry_run(q):
    slots = slot_names(q.gpus, q.a.jobs_per_gpu)
    now = time.time()
    claims, failed = {}, {}
    if q.state.path.exists():
        with q.state.locked() as st:
            claims, failed = dict(st["claims"]), dict(st["failed"])
    todo, lines = [], []
    for j in q.jobs:
        n = j["name"]
        if is_done(q.out, j):
            lines.append(f"  done     {n}")
        elif n in claims and not q.state.stale(claims[n], now):
            c = claims[n]
            lines.append(f"  running  {n} (claimed by {c.get('host')}:{c.get('pid')} slot {c.get('slot')})")
        else:
            if n in failed and not q.a.retry_failed:
                lines.append(f"  skip     {n} (failed earlier: {failed[n].get('why')})")
                continue
            todo.append(j)
    print(f"{len(q.jobs)} jobs, {len(todo)} to run on {len(slots)} slots "
          f"(GPUs {','.join(q.gpus)} x {q.a.jobs_per_gpu}), output {q.out}")
    if q.env.get("TORCHINDUCTOR_CACHE_DIR"):
        print(f"compile cache: {q.env['TORCHINDUCTOR_CACHE_DIR']}")
    if q.deadline:
        print(f"no new jobs after {q.deadline:%Y-%m-%dT%H:%M:%SZ}")
    print("\n".join(lines))
    for i, j in enumerate(todo):
        where = f"gpu{slots[i][0]}.{slots[i][1]}" if i < len(slots) else "next free slot"
        print(f"  {i + 1:3d}. {where:14s} {j['name']}")
        for step, cmd in q.commands(j):
            print(f"         {step}: CUDA_VISIBLE_DEVICES={slots[i % len(slots)][0] if i < len(slots) else '?'} "
                  f"{shlex.join(cmd)}")
    if q.a.on_done:
        print(f"at the end: {q.a.on_done}")
    if q.a.pod_at_end != "none":
        print(f"at the end: {'copy out with: ' + q.a.copy_out + ', then ' if q.a.copy_out else ''}"
              f"{q.a.pod_at_end} the pod {os.environ.get('RUNPOD_POD_ID') or '(RUNPOD_POD_ID not set)'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the top of lora_queue.py for the queue file format.")
    p.add_argument("--queue", required=True, help="JSON Lines queue file, one LoRA per line")
    p.add_argument("--out", required=True, help="runs folder: one subfolder per job, progress.log, .queue/ state")
    p.add_argument("--gpus", default="all", help='GPU indices, e.g. "0,1", or "all" visible (default)')
    p.add_argument("--jobs-per-gpu", type=int, default=1, help="jobs at once on each GPU (2 suits a 24 GB card)")
    p.add_argument("--model", default="d62-1224", help="train_lora.py --model for every step ('' to leave it out)")
    p.add_argument("--train-args", default="", help='extra train arguments for every job, e.g. "--compile reduce-overhead"')
    p.add_argument("--max-failures", type=int, default=0, help="stop taking new jobs after K failed jobs (0: never)")
    p.add_argument("--timeout", type=float, default=0, help="per-job time limit in minutes, all steps (0: none)")
    p.add_argument("--deadline", default="", help='no new jobs after this: a UTC time ("2026-12-27T06:00Z") or a '
                   'duration from now ("6h", "90m")')
    p.add_argument("--on-done", default="", help="shell command run once at the end (not after Ctrl-C); "
                   "LORA_QUEUE_REASON is done, failures or deadline")
    p.add_argument("--pod-at-end", choices=("none", "stop", "terminate"), default="none",
                   help="RunPod: stop or terminate this pod (RUNPOD_POD_ID) at the end: queue finished, deadline "
                   "passed, or failure cap hit (not after Ctrl-C)")
    p.add_argument("--copy-out", default="", help="with --pod-at-end: shell command run first to copy the runs off "
                   "the pod; if it fails, terminate becomes stop")
    p.add_argument("--retry-failed", action=argparse.BooleanOptionalAction, default=True,
                   help="on start, put jobs that failed in an earlier run back in the queue (default: yes)")
    p.add_argument("--trainer-cmd", default="", help="command that stands in for 'python train_lora.py' (testing)")
    p.add_argument("--workdir", default=None, help="working folder for the commands (default: the current one)")
    p.add_argument("--compile-cache", default=".torchinductor-cache", help="TORCHINDUCTOR_CACHE_DIR shared by all "
                   "jobs, unless already set in the environment ('' to leave it alone)")
    p.add_argument("--stale-after", type=float, default=600, help="seconds without a heartbeat before another "
                   "process's claim counts as abandoned")
    p.add_argument("--beat", type=float, default=30, help="heartbeat interval in seconds")
    p.add_argument("--stagger", type=float, default=2, help="seconds between starting slots")
    p.add_argument("--poll", type=float, default=1, help="seconds between child checks")
    p.add_argument("--kill-grace", type=float, default=30, help="seconds between SIGTERM and SIGKILL")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    a = p.parse_args(argv)
    if a.jobs_per_gpu < 1:
        p.error("--jobs-per-gpu must be at least 1")
    jobs = load_queue(a.queue)
    gpus = visible_gpus() if a.gpus == "all" else [g.strip() for g in a.gpus.split(",") if g.strip()]
    if not gpus:
        p.error("no GPUs found; pass --gpus")
    if a.deadline:
        try:
            parse_deadline(a.deadline)
        except ValueError:
            p.error(f"--deadline {a.deadline!r}: use a UTC time like 2026-12-27T06:00Z or a duration like 6h")
    q = Queue(a, jobs, gpus)
    if a.pod_at_end == "terminate":
        print("WARNING: --pod-at-end terminate deletes this pod and its container disk at the end. Outputs are lost "
              "unless --out is on a network volume or --copy-out copies them off.", file=sys.stderr, flush=True)
    if a.dry_run:
        dry_run(q)
        return 0
    signal.signal(signal.SIGINT, q.interrupt)
    signal.signal(signal.SIGTERM, q.interrupt)
    return q.run()


if __name__ == "__main__":
    sys.exit(main())
