"""Measure the supplied Reference-Mean Guidance draws, or repeat them with the public weights."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROMPTS = (
    'gem', 'golden flask', 'large coin', 'button',
    'harp', 'watering can', 'anchor', 'feather',
    'pineapple', 'apple', 'carrot', 'pear',
    'bicycle', 'sailboat', 'airplane', 'train engine',
)
SEEDS = (21, 22, 23, 24)
ARMS = ('O', 'U', 'AP', 'BP', 'AQ', 'BQ', 'MP', 'MQ')
BANKS = ('U', 'AP', 'BP', 'AQ', 'BQ')
ROWS = [(prompt, seed) for prompt in PROMPTS for seed in SEEDS]


def tiles(path, rows, cols):
    """Lossless 32 px RGBA cells in row-major order, no margins or labels."""
    with Image.open(path) as image:
        if image.size != (32 * cols, 32 * rows) or image.mode != 'RGBA':
            raise ValueError(f'Expected {rows} x {cols} RGBA cells in {path}')
        return np.asarray(image).reshape(rows, 32, cols, 32, 4).swapaxes(1, 2)


def references():
    return dict(zip(BANKS, tiles(HERE / 'banks.png', len(BANKS), 4)))


def guides(banks):
    import rmg_sampler as R

    args = (.25, 64., .15)
    guides = {'O': None}
    for arm, bank in banks.items():
        guide = R.make_rmg([Image.fromarray(tile) for tile in bank], *args)
        guides[arm] = guide
        if arm.startswith('A'):
            # Zero in model coordinates, not black pixels. Clear RGB for matching AND correction.
            masks = guide.bank.reshape(-1, 4, 32, 32).clone()
            masks[:, :3] = 0
            guides['M' + arm[1]] = R.ReferenceMeanGuidance(masks, *args)
    return guides


def draw(banks, path, device):
    import torch
    import rmg_sampler as R

    G = R.G
    torch.manual_seed(21)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(device)
    checkpoint = G.solstice_hub.checkpoint()
    if G.file_sha256(checkpoint, cache=None) != 'de8931a0e27702f65bb1e079662bc7d720649b8636cd55754de631015c831399':
        raise ValueError('Expected the 1.0 Turbo 20-step checkpoint')
    backend = G.TorchBackend(checkpoint, device)
    encoder = G.TextEncoder('prism-60m', device, 'fp32')
    controls = guides(banks)
    sheet = Image.new('RGBA', (32 * len(ARMS), 32 * len(ROWS)))
    for block, start in enumerate(range(0, len(ROWS), 16)):
        prompts, seeds = zip(*ROWS[start:start + 16])
        c, u = encoder.encode_many(list(prompts))
        for arm in ARMS[block:] + ARMS[:block]:
            x = R.sample(backend, c, u, 20, 4., 21, 'euler', batch=16, seeds=seeds, rmg=controls[arm])
            if not torch.isfinite(x).all():
                raise ValueError(f'Non-finite output in block {block}, {arm}')
            for i, sprite in enumerate(G.to_images(x)):
                sheet.paste(sprite, (32 * ARMS.index(arm), 32 * (start + i)))
    sheet.save(path)


def measure(sprites, banks):
    masks = {name: banks[name][..., 3] > 0 for name in ('AP', 'AQ', 'U')}
    fixtures = {tile.tobytes() for bank in banks.values() for tile in bank}
    rows = []
    for (prompt, seed), row in zip(ROWS, sprites):
        for arm, image in zip(ARMS, row):
            visible = image[..., 3] > 0
            pixels = image[visible, :3].astype(float)
            best = {}
            for name, bank in masks.items():
                overlap = (visible & bank).sum((1, 2)) / (visible | bank).sum((1, 2))
                best[name] = overlap.max()
            rows.append(dict(prompt=prompt, seed=seed, arm=arm, area=visible.sum(),
                             border=int(visible[[0, -1]].any() or visible[:, [0, -1]].any()),
                             copy=int(image.tobytes() in fixtures), off=int(np.array_equal(image, row[0])),
                             br=(pixels[:, 2] - pixels[:, 0]).mean() if len(pixels) else np.nan,
                             layout=best['AP'] - best['AQ'], **best))
    return rows


def report(rows):
    # Keep a prompt's four seeds and every matched comparison together when resampling.
    n = len(PROMPTS)
    samples = np.random.default_rng(0).integers(n, size=(10_000, n))

    def interval(values):
        means = values.reshape(n, len(SEEDS)).mean(1)
        lo, hi = np.percentile(means[samples].mean(1), [2.5, 97.5])
        return f'{values.mean():.4f} [{lo:.4f}, {hi:.4f}]'

    def column(arm, key):
        return np.array([r[key] for r in rows if r['arm'] == arm])

    print('Arm   B-R    Layout  Edge count, fraction [95%]   Empty  Exact')
    for arm in ARMS:
        edge = column(arm, 'border')
        print(f"{arm:3} {column(arm, 'br').mean():7.2f} {column(arm, 'layout').mean():7.4f} "
              f"{edge.sum():3} {interval(edge)} {sum(column(arm, 'area') == 0):5} {sum(column(arm, 'copy')):5}")
    print('Pair     Measure   Mean difference [95%]       Positive count, fraction [95%]')
    for a, b, key in [('AP', 'BP', 'br'), ('AQ', 'BQ', 'br'), ('AP', 'AQ', 'layout'),
                      ('BP', 'BQ', 'layout'), ('MP', 'MQ', 'layout')]:
        delta = column(a, key) - column(b, key)
        print(f'{a} - {b}  {key:7}   {interval(delta):30} {(delta > 0).sum()} {interval(delta > 0)}')


def examples(sprites, banks):
    picks = [('gem', 23), ('button', 22), ('watering can', 24), ('pineapple', 21), ('train engine', 24)]
    panel = Image.new('RGB', (1000, 704), '#202534')
    pen = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=19)

    def cell(i, j, image):
        tile = Image.new('RGB', (32, 32), '#888888' if i else '#42495b')
        tile.paste(Image.fromarray(image), mask=Image.fromarray(image[..., 3]))
        panel.paste(tile.resize((96, 96), Image.Resampling.NEAREST), (155 + j * 106, 40 + i * 110))

    pen.text((10, 76), 'Reference 1', font=font)
    for j, arm in enumerate(ARMS):
        pen.text((203 + j * 106, 20), arm if arm != 'O' else 'Off', anchor='mm', font=font)
        if arm == 'O':
            continue
        if arm.startswith('M'):
            tile = banks['A' + arm[1]][0].copy()
            tile[..., :3] = 128  # display only; the tensor uses exact zero
            tile[..., :3][tile[..., 3] == 0] = 0
        else:
            tile = banks[arm][0]
        cell(0, j, tile)
    for i, (prompt, seed) in enumerate(picks, 1):
        pen.text((10, 62 + i * 110), f'{prompt}\nseed {seed}', spacing=6, font=font)
        for j, image in enumerate(sprites[ROWS.index((prompt, seed))]):
            cell(i, j, image)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/reference-mean-guidance'))
    parser.add_argument('--draw', action='store_true', help='redraw all rows instead of reading the saved sheet')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    banks = references()
    path = HERE / 'sprites.png'
    if args.draw:
        path = args.output / 'sprites.png'
        if path.resolve() == HERE / 'sprites.png':
            parser.error('choose an output folder outside the saved results')
        draw(banks, path, args.device)
    sprites = tiles(path, len(ROWS), len(ARMS))
    rows = measure(sprites, banks)
    with (args.output / 'diagnostics.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    examples(sprites, banks).save(args.output / 'examples.png')
    report(rows)


if __name__ == '__main__':
    main()
