"""The tables and the intervals in README.md, from recount.csv, recount-again.csv, results.csv and eye.csv.

    python research/topological-guidance/table.py

recount.csv has what was seen in each sprite, by the rules in counting-rules.md: a line for each prompt and method, a space
between groups of seeds and a comma between sprites. In the Turbo test a group costs 60 model runs, which is three sprites
without guidance or two with it. Group g starts at seed 600000 + 3g. results.csv has the same groups with a digit for every
sprite: 1 where the computed count of separate shapes and holes is the target in prompts.csv. That isn't a count of objects.
The 95% intervals resample the prompts, then the groups of each, 10,000 times.
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ASKED = {"silver chain with two links, horizontal": 2, "steel chain with three links, vertical": 3,
         "rusty chain with three big links, side by side": 3, "bronze chain with four oval links, horizontal": 4,
         "two gold coins, side by side, separate": 2, "three silver coins in a row, separate": 3,
         "four gold coins in two rows": 4, "five bronze coins, separate": 5, "playing card, five of hearts": 5,
         "white die showing four black pips, front view": 4, "red mushroom with three white spots, front view": 3,
         "blue shield with three yellow stars, front view": 3, "green dragon egg with five yellow spots, front view": 5}
NUMBERS = ("chain", "coins", "colour")
SUBJECTS = {"Chains": ("chain",), "Coins": ("coins",), "Hearts, pips, spots and stars": ("colour",),
            "**All prompts with a number**": NUMBERS, "Scissors, whole with both handles open": ("scissors",),
            "**Numbers and scissors**": ("scissors", *NUMBERS), "Rings and mugs, whole and open": ("ring", "mug")}


def lines(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def number(seen):
    """The number of objects, or None for "can't tell". A card is hearts/marks: the hearts count."""
    return None if seen.startswith("?") else int(re.match(r"\d+", seen)[0])


def right(prompt, seen):
    return number(seen) == ASKED[prompt] if prompt in ASKED else seen == "o"


def apart(prompt, seen):
    """The right number of coins, none touching another."""
    return right(prompt, seen) and "t" not in seen


def recount(test=right):
    """{(model, method): {(subject, prompt): [groups, sprites in a group]}}"""
    out = defaultdict(dict)
    for r in lines("recount.csv"):
        out[r["model"], r["method"]][r["subject"], r["prompt"]] = np.array(
            [[test(r["prompt"], s) for s in g.split(",")] for g in r["seen"].split()], dtype=float)
    return out


def shapes():
    """The same for the computed count of shapes, all 64 groups."""
    out = defaultdict(dict)
    for r in lines("results.csv"):
        out[r["model"], r["method"]][r["subject"], r["prompt"]] = np.array([[float(c) for c in g] for g in r["matches"].split()])
    return out


def interval(gains, draws=10000, seed=0):
    """Percent points: the mean over prompts of gains [[groups], ...], and its 95% interval."""
    pick, means = np.random.default_rng(seed), []
    for _ in range(draws):
        chosen = [gains[p] for p in pick.integers(len(gains), size=len(gains))]
        means.append(np.mean([g[pick.integers(len(g), size=len(g))].mean() for g in chosen]))
    low, high = np.percentile(means, [2.5, 97.5])
    return f"{100 * np.mean([g.mean() for g in gains]):+.0f} [{100 * low:+.0f}, {100 * high:+.0f}]"


def pairs(data, model, method, subjects):
    plain, other = data[model, "none"], data[model, method]
    return [(plain[k], other[k]) for k in plain if k[0] in subjects and k in other]


def percent(arrays):
    return f"{100 * np.mean([a.mean() for a in arrays]):.0f}%"


def same_seeds(both):
    return interval([(b - a[:, :b.shape[1]]).mean(1) for a, b in both])


def equal_cost(data, subjects=SUBJECTS):
    """Turbo: sprites that are right, and groups of 60 model runs with at least one."""
    for name, kinds in subjects.items():
        both = pairs(data, "turbo", "guided", kinds)
        one, two = [a.max(1) for a, _ in both], [b.max(1) for _, b in both]
        yield (f"| {name} | {percent([a for a, _ in both])} | {percent([b for _, b in both])} | {same_seeds(both)} "
               f"| {percent(one)} | {percent(two)} | {interval([b - a for a, b in zip(one, two)])} |")


def by_prompt(data, computed):
    """Right by our count, per sprite and per group, and the computed count on the same sprites."""
    for k, a in data["turbo", "none"].items():
        b = data["turbo", "guided"][k]
        c, d = (computed["turbo", m][k][:len(a)] for m in ("none", "guided"))
        yield f"| {k[1]} | {percent([a])} | {percent([b])} | {percent([a.max(1)])} | {percent([b.max(1)])} | {percent([c])} | {percent([d])} |"


def coins_apart(data):
    for k, a in data["turbo", "none"].items():
        if "separate" in k[1]:
            b = data["turbo", "guided"][k]
            yield f"| {k[1]} | {percent([a])} | {percent([b])} | {percent([a.max(1)])} | {percent([b.max(1)])} |"


def disagree(data, computed):
    """How often the computed count and ours disagree, in each direction."""
    for name, kinds in (("Chains", ("chain",)), ("Coins", ("coins",)), ("Hearts, pips, spots and stars", ("colour",)), ("**All 13**", NUMBERS)):
        cells = []
        for method in ("none", "guided"):
            keys = [k for k in data["turbo", method] if k[0] in kinds]
            ours = np.concatenate([data["turbo", method][k].ravel() for k in keys]) > 0
            theirs = np.concatenate([computed["turbo", method][k][:len(data["turbo", method][k])].ravel() for k in keys]) > 0
            cells += [f"{(theirs & ~ours).sum()} of {theirs.sum()}", f"{(ours & ~theirs).sum()} of {ours.sum()}"]
        yield f"| {name} | " + " | ".join(cells) + " |"


def sprite_by_sprite(data, model, method, subjects=SUBJECTS):
    for name, kinds in subjects.items():
        both = pairs(data, model, method, kinds)
        if both:
            yield f"| {name} | {percent([a[:, :b.shape[1]] for a, b in both])} | {percent([b for _, b in both])} | {same_seeds(both)} |"


def unsure():
    """Chains where the links couldn't be told apart."""
    out = []
    for method in ("none", "guided"):
        seen = [s for r in lines("recount.csv") if (r["model"], r["method"], r["subject"]) == ("turbo", method, "chain")
                for s in re.split("[ ,]", r["seen"])]
        out.append(f"{sum(s.startswith('?') for s in seen)} of {len(seen)}")
    return f"{out[0]} chains without guidance and {out[1]} with it"


def again():
    """The random tenth that a second reader counted too: {kind: [(ours, theirs, same number, same verdict)]}"""
    out = defaultdict(list)
    for r in lines("recount-again.csv"):
        a, b = r["first"], r["second"]
        same = number(a) == number(b) if r["prompt"] in ASKED else a == b
        out[r["subject"]].append((a, b, same, right(r["prompt"], a) == right(r["prompt"], b)))
    return out


def agreement():
    for name, kinds in (("Chains", ("chain",)), ("Coins", ("coins",)), ("Hearts, pips, spots and stars", ("colour",)),
                        ("Scissors", ("scissors",)), ("Rings and mugs", ("ring", "mug"))):
        rows = [x for k in kinds for x in again()[k]]
        yield f"| {name} | {sum(x[2] for x in rows)} of {len(rows)} | {sum(x[3] for x in rows)} of {len(rows)} |"


def marks():
    """Sprites marked bad among those where the computed count matched."""
    n = defaultdict(list)
    for r in lines("eye.csv"):
        n[r["method"]].append(int(r["bad"]))
    return f"{sum(n['none'])} of {len(n['none'])} without guidance and {sum(n['guided'])} of {len(n['guided'])} with it"


LAST = {"Numbers and scissors": ("scissors", *NUMBERS)}


def main():
    data, computed = recount(), shapes()
    for title, rows in (("Turbo 20-step, our count", equal_cost(data)), ("By prompt", by_prompt(data, computed)),
                        ("Coins, right number and none touching", coins_apart(recount(apart))),
                        ("Computed match but not right; right but no computed match", disagree(data, computed)),
                        ("Regular, our count, the same seeds", sprite_by_sprite(data, "regular", "guided")),
                        ("Can't tell", [unsure()]), ("Second reader: same number, same verdict", agreement()),
                        ("Marked bad", [marks()]), ("Computed count, equal cost, 64 groups", equal_cost(computed, LAST))):
        print("\n".join(["", title, *rows]))
    for model, method in computed:
        if method != "none":
            print("\n".join(["", f"Computed count, {model}, {method}, the same seeds", *sprite_by_sprite(computed, model, method, LAST)]))


if __name__ == "__main__":
    main()
