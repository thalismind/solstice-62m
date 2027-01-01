"""Arrange the 15-call review examples from existing PNGs, without sampling."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def examples(root):
    seeds = (Path(__file__).parent / 'data/fresh/seeds.txt').read_text().splitlines()
    font = ImageFont.truetype('DejaVuSans.ttf', 16)
    sheet = Image.new('RGB', (678, 3 * 438), '#20242a')
    draw = ImageDraw.Draw(sheet)
    for i, (pid, title) in enumerate([(21, 'Handstand'), (26, 'Watering can'), (62, 'Circus tent')]):
        top = 438*i
        draw.text((12, top+11), f'{pid}   {title}', font=font, fill='white')
        for j, (arm, label) in enumerate([('fitted', 'Fitted Euler'), ('bns_fitted', 'Fitted BNS'),
                                          ('euler', 'Uniform Euler')]):
            y = top + 38 + j*132
            draw.text((12, y+54), label, font=font, fill='white')
            for k, seed in enumerate(seeds):
                x = 146 + k*132
                for dx in range(0, 128, 16):
                    for dy in range(0, 128, 16):
                        color = '#bbbcc1' if (dx+dy) % 32 else '#dedfe1'
                        draw.rectangle((x+dx, y+dy, x+dx+15, y+dy+15), fill=color)
                with Image.open(root / '15' / arm / seed / f'{pid}.png') as im:
                    cell = im.resize((128, 128), Image.Resampling.NEAREST)
                    sheet.paste(cell, (x, y), cell)
    return sheet


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='directory containing 15/LABEL/SEED/PROMPT.png')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    examples(args.root).save(args.output)
