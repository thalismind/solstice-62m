"""Cross the final Euler update on two synthetic histories. No field or capture API."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np


EXAMPLE = '1042c4b479f56dd87b1572639bff21749078cd21cbc5311eb4c15be3c6b642c5'
SCHEMA = 'turbo-euler-20-f32-half-update-v1'
STEPS = {'base': 20, 'alternate': 20, 'half': 20, 'repeat': 20, 'r40': 40, 'r80': 80, 'r160': 160}
PINS = ('checkpoint', 'encoder', 'prompt', 'conditioning', 'noise', 'runtime')
FEATURES = ('tip', 'dot', 'line')
ANCHORS = ('r40', 'r80', 'r160')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def advance(x, v, times, dtype):
    # The stored velocity belongs to the FP32 start. Cast only for the update.
    dt = np.diff(times.astype(np.float64)).astype(dtype)[:, None, None, None]
    return (x.astype(dtype) + dt * v.astype(dtype)).astype(np.float32)


def read_case(raw):
    """Read one immutable snapshot. Check actual state recurrences, not just metadata."""
    fields = {'schema': ('S64', ()), 'marks': ('?', (3, 32, 32))}
    for name, n in STEPS.items():
        fields[name + '_pins'] = ('S64', (len(PINS),))
        fields[name + '_t'] = ('<f4', (n + 1,))
        fields[name + '_x'] = ('<f4', (n + 1, 4, 32, 32))
        fields[name + '_v'] = ('<f4', (n, 4, 32, 32))
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(sorted(archive.namelist()) == sorted(k + '.npy' for k in fields),
                'missing, duplicate or unexpected NPZ members')
        data = {}
        for key, (dtype, shape) in fields.items():
            member = key + '.npy'
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            require(archive.getinfo(member).file_size <= size + 1024, f'{key}: oversized member')
            stream = io.BytesIO(archive.read(member))
            # Check the header *before* allocating. No pickle or dynamic object arrays.
            fmt = np.lib.format
            require(fmt.read_magic(stream) == (1, 0), f'{key}: expected NPY v1')
            dims, fortran, kind = fmt.read_array_header_1_0(stream)
            require(dims == shape and not fortran and kind == dtype, f'{key}: invalid shape/order/dtype')
            payload = stream.read()
            require(len(payload) == size, f'{key}: invalid payload length')
            a = np.frombuffer(payload, dtype=dtype).reshape(shape)
            if a.dtype.kind == 'f':
                require(np.isfinite(a).all(), f'{key}: nonfinite')
            data[key] = a
    require(data['schema'].item() == SCHEMA.encode(), 'unsupported protocol')
    pins = data['base_pins']
    require(all(re.fullmatch(b'[0-9a-f]{64}', p) for p in pins), 'invalid SHA256 pins')
    noise = data['base_x'][0].tobytes()
    require(hashlib.sha256(noise).hexdigest().encode() == pins[PINS.index('noise')], 'noise pin')
    for name in STEPS:
        t, x, v = (data[name + suffix] for suffix in ('_t', '_x', '_v'))
        require(np.array_equal(data[name + '_pins'], pins), f'{name}: pairing mismatch')
        require(x[0].tobytes() == noise, f'{name}: different noise')
        require(t[0] == 1 and t[-1] == 0 and (t[:-1] > t[1:]).all(), f'{name}: bad grid')
        if name in ('half', 'repeat'):
            require(t.tobytes() == data['base_t'].tobytes(), f'{name}: different grid')
        dtype = np.float16 if name == 'half' else np.float32
        y = advance(x[:-1], v, t, dtype)
        require(y.tobytes() == x[1:].tobytes(), f'{name}: inconsistent Euler updates')
    for coarse, fine in [('base', 'r40'), ('r40', 'r80'), ('r80', 'r160')]:
        t, u = data[coarse + '_t'], data[fine + '_t']
        require(t.tobytes() == u[::2].tobytes(), 'non-nested refinement')
        require(np.array_equal((t[:-1] + t[1:]) / 2, u[1::2]), 'expected midpoint bisection')
    alt = data['alternate_t']
    require(not np.array_equal(alt, data['base_t']) and np.isin(alt.view('<u4'), data['r40_t'].view('<u4')).all(),
            'alternate must be distinct and nested')
    require(not (data['marks'] & (data['r160_x'][-1, 3] <= 0)).any(), 'marked site not visible')
    return data


def decode(x):
    """generate.to_images, before PIL. Use signed integers for code differences."""
    z = x.astype(np.float32).clip(-1, 1)
    opaque = z[3] > 0
    rgb = np.rint((z[:3] + 1) * 127.5).astype(np.int16)
    return opaque, rgb * opaque


def rmse(x, ref):
    return float(np.sqrt(np.mean((x.astype(np.float64) - ref) ** 2)))


def metrics(x, ref):
    visible, rgb = decode(x)
    target, codes = decode(ref)
    common = visible & target
    delta = np.abs(rgb[:, common] - codes[:, common])
    return dict(rmse=rmse(x, ref), max_abs=float(np.abs(x.astype(np.float64) - ref).max()),
                alpha_lost=int((target & ~visible).sum()), alpha_gained=int((visible & ~target).sum()),
                common_visible=int(common.sum()), rgb_changed_sites=int(delta.any(axis=0).sum()),
                rgb_changed_channels=int(np.count_nonzero(delta)), rgb_abs_sum=int(delta.sum()),
                rgb_max=int(delta.max(initial=0)))


def features(x, marks):
    return {key: dict(opportunities=int(mask.sum()), lost=int((mask & (x[3] <= 0)).sum()) if mask.any() else None)
            for key, mask in zip(FEATURES, marks)}


def marked_sites(data):
    return {key: [dict(y=int(y), x=int(x), visible={r: bool(data[r + '_x'][-1, 3, y, x] > 0)
                                                   for r in ANCHORS})
                  for y, x in np.argwhere(mask)] for key, mask in zip(FEATURES, data['marks'])}


def field_consistent(data):
    # Check every observed repeated input, not just agreement of final images.
    seen = {}
    for name in STEPS:
        for t, x, v in zip(data[name + '_t'], data[name + '_x'], data[name + '_v']):
            key = (t, x.tobytes())
            value = v.tobytes()
            if seen.setdefault(key, value) != value:
                return False
    return True


# First letter: history through the penultimate update. Second: final update.
PAIRS = ('HH-BH', 'HB-BB', 'BH-BB', 'HH-HB', 'HH-BB')


def _endpoints(data):
    result = {}
    for history, arm in [('B', 'base'), ('H', 'half')]:
        x, v, t = (data[arm + suffix] for suffix in ('_x', '_v', '_t'))
        for update, dtype in [('B', np.float32), ('H', np.float16)]:
            # Each velocity belongs to this history's unprojected left state.
            y = advance(x[-2:-1], v[-1:], t[-2:], dtype)[0]
            require(np.isfinite(y).all(), f'nonfinite {history}{update}')
            if history == update:
                require(y.tobytes() == x[-1].tobytes(), f'{arm}: endpoint mismatch')
            result[history + update] = y
    return result


def _joint(reset, rollout, support):
    # Disagreement with BB, not change since the preceding knot.
    masks = dict(new=rollout & ~reset, shared=reset & rollout, recovered=reset & ~rollout)
    return dict(support=int(support.sum()), **{k: np.argwhere(m & support).tolist() for k, m in masks.items()})


def _contrast(a, b, y, decoded, common):
    delta = y[a].astype(np.float64) - y[b]
    visible, codes = decoded[a]
    ref, target = decoded[b]
    rgb = codes - target
    return dict(pair=metrics(y[a], y[b]), raw_rgba=delta.tolist(),
                alpha=(visible.astype(np.int8) - ref).tolist(),
                rgb_common=rgb[:, common].T.tolist())


def cross(raw: bytes) -> dict:
    """One synthetic NPZ v1 snapshot; no producer, field callback or new rollout."""
    require(type(raw) is bytes and len(raw) <= 16 * 1024**2, 'expected immutable case <= 16 MiB')
    with np.errstate(over='raise', invalid='raise'):
        data = read_case(raw)
        for suffix in ('_t', '_x', '_v'):
            require(data['base' + suffix].tobytes() == data['repeat' + suffix].tobytes(), 'repeat drift')
        require(field_consistent(data), 'different velocities at identical inputs')
        y = _endpoints(data)
    decoded = {key: decode(value) for key, value in y.items()}
    visible = {key: pair[0] for key, pair in decoded.items()}
    common = np.logical_and.reduce(list(visible.values()))
    reset, rollout = ('BH', 'HH')
    rgb_reset, rgb_rollout = ((decoded[key][1] != decoded['BB'][1]).any(0) for key in (reset, rollout))
    alpha = _joint(visible[reset] != visible['BB'], visible[rollout] != visible['BB'], np.ones_like(common))
    marks = marked_sites(data)
    for sites in marks.values():
        for site in sites:
            site['visible'].update({k: bool(mask[site['y'], site['x']]) for k, mask in visible.items()})
    cells = {k: dict(visible=visible[k].tolist(), raw_rgba=z.tolist(), features=features(z, data['marks']))
             for k, z in y.items()}
    contrasts = {key: _contrast(*key.split('-'), y, decoded, common) for key in PAIRS}
    interaction = {key: (np.asarray(contrasts["HH-HB"][key]) - contrasts["BH-BB"][key]).tolist()
                   for key in ("raw_rgba", "alpha", "rgb_common")}
    return dict(schema='synthetic-euler-interaction-v1', interaction=interaction,
                input_sha256=hashlib.sha256(raw).hexdigest(),
                interval=data['base_t'][-2:].tolist(), cells=cells, contrasts=contrasts,
                common_yx=np.argwhere(common).tolist(), marked_sites=marks,
                reset_vs_rollout=dict(alpha=alpha, rgb=_joint(rgb_reset, rgb_rollout, common)))


def example():
    with gzip.open(Path(__file__).with_name('synthetic.npz.gz'), 'rb') as f:
        raw = f.read(16 * 1024**2 + 1)
    require(hashlib.sha256(raw).hexdigest() == EXAMPLE, 'wrong synthetic archive')
    return raw


if __name__ == '__main__':
    print(json.dumps(cross(example()), sort_keys=True, allow_nan=False))
