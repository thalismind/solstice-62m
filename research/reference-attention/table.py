"""The tables in README.md, from the scores in results/ and the counts in faces.csv.

    python research/reference-attention/table.py

Each row of subjects.txt or poses.txt counts once, with the mean of its sprites. Brackets are 95% intervals: the rows are
resampled with replacement, 20,000 times, and the 2.5th and 97.5th percentiles of the mean are taken.
"""
import csv
import json
import random
from pathlib import Path
from statistics import mean

from draw import METHODS

HERE = Path(__file__).parent


def interval(values, draws=20000):
    pick = random.Random(0)
    means = sorted(mean(pick.choices(values, k=len(values))) for _ in range(draws))
    return means[draws * 25 // 1000], means[draws * 975 // 1000]


def main():
    with open(HERE / "faces.csv", encoding="utf-8") as file:
        faces = list(csv.DictReader(file))
    for model in ("regular", "turbo-20"):
        print(f"\n{model}, turnarounds: colours, gain over the same seed, outline, backs with a face")
        scores = json.loads((HERE / "results" / f"views-{model}.json").read_text(encoding="utf-8"))
        plain = [mean(row) for row in scores["none"]["colours"]]
        for method, score in scores.items():
            colours, outline = ([mean(row) for row in score[name]] for name in ("colours", "outline"))
            gain = [a - b for a, b in zip(colours, plain)]
            seen = [int(f["front_of_face"]) for f in faces if (f["model"], f["method"]) == (model, method)]
            print("{:28s}{:.2f}  {:+.2f} [{:+.2f}, {:+.2f}]  {:.2f}  {} of {}".format(
                METHODS["views"][method][0], mean(colours), mean(gain), *interval(gain), mean(outline), sum(seen), len(seen)))
        print(f"\n{model}, outline: nine new poses, three new colours")
        for method, score in json.loads((HERE / "results" / f"poses-{model}.json").read_text(encoding="utf-8")).items():
            outline = [mean(row) for row in score["outline"]]   # every fourth row of poses.txt is a new colour
            poses, recolours = [o for i, o in enumerate(outline) if i % 4 != 3], outline[3::4]
            print("{:28s}{:.2f} [{:.2f}, {:.2f}]  {:.2f}".format(METHODS["poses"][method][0], mean(poses), *interval(poses), mean(recolours)))


if __name__ == "__main__":
    main()
