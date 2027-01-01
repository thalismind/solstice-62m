"""The counts in README.md, from results.csv: python research/regional-prompting/table.py"""
import csv
from pathlib import Path


def main():
    with open(Path(__file__).with_name("results.csv"), encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for model in dict.fromkeys(r["model"] for r in rows):
        for task in ("parts", "grid"):
            mine = [r for r in rows if (r["model"], r["task"]) == (model, task)]
            for method in dict.fromkeys(r["method"] for r in mine):
                print(f"\n{model}, {task}, {method}")
                tests = dict.fromkeys(r["test"] for r in mine)
                for test in tests:
                    right = [int(r["right"]) for r in mine if (r["test"], r["method"]) == (test, method)]
                    print(f"  {test:46s}{sum(right)} of {len(right)}")
                print(f"  {'all':46s}{sum(int(r['right']) for r in mine if r['method'] == method)}")


if __name__ == "__main__":
    main()
