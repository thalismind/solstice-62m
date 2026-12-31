"""Build or top up the text cache of a data set ahead of time (train_model.py does the same on its own at start).

    python build_text_cache.py my-sprites                      # -> my-sprites/text_cache
    python build_text_cache.py data/my-pack --cache cache/my-pack --prompts my-prompts.txt

Use it to prepare the cache on another machine, or to see how long it takes. It encodes every string a training run
can look up: each sprite's full caption, design row and short forms, the mirrored form of each (left and right
swapped), the sheet prompts, and reordered variants if <data>/reorder_variants.jsonl exists. An existing cache only
gets the strings it lacks, in a new shard; nothing is encoded twice.

Cost, measured for the d62 data set: 110 strings per second on an RTX PRO 5000 Blackwell (bf16), 5.5 GB peak GPU
memory, about 152 KB of disk per string (int8 token states, 64 x 2304). A set has about 2 strings per sprite.
"""
import argparse
from pathlib import Path

import solstice_data as D
import solstice_textcache as TC
import train_model as T


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="a sprite folder or a pack")
    p.add_argument("--cache", default="", help="cache folder (default: <data>/text_cache)")
    p.add_argument("--prompts", default="", help='sheet prompts to include: a text file, or "none" (default: the trainer\'s built-in list)')
    p.add_argument("--reorder-variants", default="", help=f"variants file (default: <data>/{D.REORDER_FILE} if it exists)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="auto")
    p.add_argument("--list", action="store_true", help="only report how many strings are missing")
    p.add_argument("--probes", action="store_true", help="also the probe strings of train_model.py --probes")
    p.add_argument("--term-probe", action="store_true", help="also the term-swap strings of train_model.py --term-probe")
    p.add_argument("--shard-dir", default="", help="write the new shard under this folder (another disk) instead of inside --cache")
    p.add_argument("--no-reorder", action="store_true", help="leave out the reordered variants even if the variants file exists")
    a = p.parse_args(argv)
    records = D.read_records(a.data) if D.is_pack(a.data) else D.read_sprite_folder(a.data)[0]
    prompts = [] if a.prompts == "none" else ([x.strip() for x in open(a.prompts) if x.strip()] if a.prompts else T.DEFAULT_PROMPTS)
    a.p_reorder = 0.0 if a.no_reorder else (1.0 if (a.reorder_variants or (Path(a.data) / D.REORDER_FILE).exists()) else 0.0)
    strings = T.needed_strings(records, a, prompts)
    cache = a.cache or str(Path(a.data) / "text_cache")
    if a.list:
        miss = TC.missing_strings(cache, strings)
        print(f"{cache}: {len(strings)} strings needed, {len(miss)} missing "
              f"(about {len(miss) * TC.BYTES_PER_STRING / 2**30:.1f} GB, {len(miss) / TC.MEASURED_STRINGS_PER_SECOND / 60:.0f} min at the measured 110 strings/s)")
        return
    TC.ensure_cache(cache, strings, T.pick_device(a.device), a.batch, shard_dir=a.shard_dir)


if __name__ == "__main__":
    main()
