"""Grid comparisons, paired statistics and sheet layout. No sampler or input files."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

arms = ['fitted', 'shifted', 'uniform']
labels = {'reference': 'Regular 30', 'fitted': 'Fitted 8', 'shifted': 'Shift 8', 'uniform': 'Uniform 8'}
colors = ['#892f3d', '#1a5888', '#28644e', '#525169']


def comparison_plan(dev_mse, grids):
    """Freeze the fitter's strict-improvement rule; never consult holdout or replay losses."""
    control = 'shifted' if dev_mse['shifted'] < dev_mse['uniform'] else 'uniform'
    # The public default for eight steps is exactly these binary fractions.
    times = dict(grids, uniform=[1 - i / 8 for i in range(9)])
    canonical = {}
    for arm in ('uniform', 'shifted', 'fitted'):
        canonical.setdefault(tuple(times[arm]), arm)
    aliases = {a: canonical[tuple(times[a])] for a in arms if canonical[tuple(times[a])] != a}
    unique = [a for a in arms if a not in aliases]
    return dict(primary_control=control, selection='minimum dev_mse; uniform wins ties',
                primary_contrast='fitted_minus_' + control,
                primary_status='identical_grid' if times['fitted'] == times[control] else 'distinct_grids',
                identical_grid_aliases=aliases, blind_arms=unique if len(unique) > 1 else [])


def page(out, split, start, prompts, sprites, seeds, plan, blind=False):
    """Eight subjects per sheet. Four seeds per subject, fixed reading order."""
    font = ImageFont.truetype('DejaVuSans-Bold.ttf', 20)
    title = ImageFont.truetype('DejaVuSans-Bold.ttf', 32)
    side = 5 * 32
    width = 208 + side * len(seeds)
    candidates = plan['blind_arms'] if blind else ['reference'] + arms
    block = 80 + side * len(candidates)
    image = Image.new('RGB', (2 * width + 12, 80 + 4 * block), '#202735')
    draw = ImageDraw.Draw(image)
    name = f'{split}-{start+1:02d}-{start+len(prompts):02d}.png'
    draw.text((12, 15), f'Solstice 62M 1.0   /   Prism 60M   /   {split}   /   seeds {", ".join(map(str, seeds))} left to right', 'white', title)
    key = []
    for j, prompt in enumerate(prompts):
        x, y = (j % 2) * (width + 12), 80 + j // 2 * block
        caption = f'{start+j+1:02d}. {prompt}'
        assert draw.textlength(caption, font) < width - 8, caption
        draw.text((x+4, y+22), caption, 'white', font)
        rows = np.random.default_rng(9381 + start + j).permutation(candidates) if blind else candidates
        for k, arm in enumerate(rows):
            label = 'ABC'[k] if blind else labels[arm]
            if not blind and arm in plan['identical_grid_aliases']:
                label += '\n= ' + labels[plan['identical_grid_aliases'][arm]]
            top = y + 80 + k * side
            draw.rectangle((x, top, x+199, top+side-1), fill=colors[3 if blind else k])
            draw.text((x+100, top+side//2), label, 'white', font, anchor='mm')
            if blind:
                key.append(dict(prompt_id=start+j+1, row=label, arm=str(arm)))
            for col, seed in enumerate(seeds):
                tile = sprites[start+j, seed, arm].resize((side, side), Image.Resampling.NEAREST)
                origin = (x+208+col*side, top)
                draw.rectangle((*origin, origin[0]+side-1, top+side-1), fill='#b4bdc7' if col % 2 else '#c8cfd6')
                image.paste(tile, origin, tile)
    image.save(out / ('blind' if blind else 'sheets') / name)
    return key


def report(loss, seeds, groups, plan):
    # Axis order: prompt, seed, arm. Same seed panel for every prompt.
    def means(x):
        return dict(zip(arms, x.mean(axis=(0, 1)).tolist()))

    report = {'overall': means(loss), 'by_seed': {str(s): means(loss[:, i:i+1]) for i, s in enumerate(seeds)},
              'by_group': {g: means(x) for g, x in zip(groups, np.split(loss, len(groups)))}}
    rng = np.random.default_rng(487)
    idx = rng.integers(len(loss), size=(10000, len(loss)))
    aliases = plan['identical_grid_aliases']
    for a, b in [(0,2), (0,1), (1,2)]:
        delta = loss[:, :, a] - loss[:, :, b]
        paired = delta.mean(axis=1)
        baseline = loss[:, :, b].mean()
        identical = aliases.get(arms[a], arms[a]) == aliases.get(arms[b], arms[b])
        report[arms[a] + '_minus_' + arms[b]] = {
            'identical_grid': identical,
            'mean_delta': float(delta.mean()), 'relative_percent': float(100 * delta.mean() / baseline) if baseline else None,
            'paired_mean_delta_by_seed': {str(s): float(delta[:, i].mean()) for i, s in enumerate(seeds)},
            'prompt_bootstrap_95_conditional_on_shared_seeds': None if identical else
                np.percentile(paired[idx].mean(1), [2.5, 97.5]).tolist(),
            'prompt_wins': int((paired < 0).sum()), 'prompt_ties': int((paired == 0).sum()),
            'pair_wins': int((delta < 0).sum()), 'pair_ties': int((delta == 0).sum())}
    return report
