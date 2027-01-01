"""The counts in README.md, from results.csv and items.csv: python research/diffedit/table.py"""
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent


def read(name):
    with open(HERE / name, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    edits = read("results.csv")
    print("yes / partly / no")
    for kind, room in (("swap", "0"), ("swap", "3"), ("add", "0"), ("add", "3"), ("recolour", "0")):
        line = f"{kind}, room {room}"
        for model in ("regular", "turbo-20"):
            n = Counter(r["verdict"] for r in edits if (r["model"], r["kind"], r["room"]) == (model, kind, room))
            line += f"   {model}: {n['yes']} / {n['partly']} / {n['no']}"
        print(line)
    print("\nsame, for each edit with room 3 (recolours: room 0)")
    for name in dict.fromkeys(r["edit"] for r in edits):
        line = f"{name:28s}"
        for model in ("regular", "turbo-20"):
            line += f"{model}: " + ", ".join(r["verdict"] for r in edits if (r["model"], r["edit"]) == (model, name)
                                              and (r["room"] == "3" or r["kind"] == "recolour")).ljust(18)
        print(line)
    print("\nitems found")
    for model in ("regular", "turbo-20"):
        for question in ("another colour", "left out"):
            found = [int(r["found"]) for r in read("items.csv") if (r["model"], r["question"]) == (model, question)]
            print(f"{model}, {question}: {sum(found)} of {len(found)}")


if __name__ == "__main__":
    main()
