"""Only parser, local records, CPU draws, and small tensor files. No model or updates."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch
import lora_benchmark as bench
import train_lora as public
import lora_fixture as fixture


class Benchmark(unittest.TestCase):
    def test_dry_entry(self):
        flags = '''train --data slice --out out --checkpoint teacher --fixture f --steps 1000 --batch 4 --epoch-shuffle
                   --rank 16 --alpha 16 --seed 42 --device cuda --text-encoder t5gemma --schedule constant
                   --flip 0 --p-empty 0 --prior-frac 0 --log-step-losses --compile blocks --fast-bf16 --fuse-ab
                   --triton-train all --ab-tiles --ab-split --ab-shadow --trim-prompt --sparse-sc --prefetch-sc
                   --share-kv --manifest-sha256'''.split() + ['a'*64, '--benchmark']
        with patch.object(public, 'use_teacher', side_effect=AssertionError), patch.object(bench.os, 'execv', side_effect=AssertionError):
            for stage in ('preflight', 'prepare-cpu', 'prepare-gpu'):
                public.main(flags + [stage])
            public.main(flags + ['torch'])
            public.main(flags + ['rust', '--native-bin', 'native', '--native-sha256', 'b'*64])
            for bad in ('--no-share-kv', '--no-prefetch-sc', '--prior-frac 0.1', '--steps 999', '--batch 8'):
                with self.assertRaises(ValueError):
                    public.main(flags + ['torch'] + bad.split())

    def test_training_split(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / 'images').mkdir()
            image = root / 'images/1.png'
            image.write_bytes(b'placeholder')
            row = dict(file='images/1.png', caption='one', source_id='sample', sha256=bench.digest(image))
            def prepare(records, source='solstice-original', split='train'):
                path = root / 'captions.jsonl'
                path.write_text('\n'.join(map(json.dumps, records)))
                pin = bench.digest(path)
                (root / 'provenance.json').write_text(json.dumps(dict(source=source, split=split, seed=42,
                                                         source_sha256='a'*64, manifest_sha256=pin)))
                return pin
            rows = [row]
            for i in range(2, 1001):
                name = f'images/{i:04d}.png'
                (root / name).write_bytes(b'placeholder')
                rows.append(dict(row, file=name, source_id=str(i)))
            pin = prepare(rows)
            self.assertEqual(bench.corpus(root, pin)[0], sorted(rows, key=lambda r: r['file']))
            with self.assertRaises(ValueError):
                bench.corpus(root, '0'*64)
            with self.assertRaises(ValueError):
                bench.corpus(root, prepare(rows[:826]))
            for records in ([row, row], [dict(row, caption='')], [dict(row, file='../1.png')], [dict(row, sha256='0'*64)]):
                with self.assertRaises(ValueError):
                    bench.corpus(root, prepare(records + rows[len(records):]))
            for options in (dict(source='unrelated'), dict(split='test')):
                with self.assertRaises(ValueError):
                    bench.corpus(root, prepare(rows, **options))

    def test_draw_fixture_roundtrip(self):
        x = torch.empty(4, 4, 32, 32)
        draws = list(public.sc_draws(x, 1., 10, torch.Generator().manual_seed(42)))
        with TemporaryDirectory() as d:
            path = Path(d) / 'schedule.safetensors'
            save_file(dict(time=torch.stack([r[0] for r in draws]), sc=torch.stack([r[2] for r in draws])), path)
            f = load_file(path)
            torch.manual_seed(42)
            for i, (t, eps, use, rows) in enumerate(public.sc_draws(x, 1., 10)):
                self.assertTrue(torch.equal(t, f['time'][i]) and torch.equal(use, f['sc'][i]))
                self.assertTrue(torch.equal(eps, draws[i][1]) and torch.equal(rows, use.nonzero().flatten()))

    def test_optimization_oom_fails_benchmark(self):
        def oom(*args):
            raise torch.OutOfMemoryError('mock OOM')
        clock = SimpleNamespace(checked=[])
        with self.assertRaises(torch.OutOfMemoryError):
            bench.checked_optimizations(clock, oom, None, ['sparse_sc'])
        self.assertEqual(clock.checked, [])
        self.assertIsNone(bench.checked_optimizations(None, oom, None, ['sparse_sc']))
        bench.checked_optimizations(clock, lambda *a: 'ok', None, ['sparse_sc'])
        self.assertEqual(clock.checked, ['sparse_sc'])

    def test_no_compiled_path_rejected(self):
        clock = bench.Clock.__new__(bench.Clock)
        clock.before = torch._dynamo.utils.counters['stats']['unique_graphs']
        with self.assertRaisesRegex(ValueError, 'compiled path'):
            clock.evidence(None)

    def test_import_conditioning_remaps_and_authenticates(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            tok = torch.zeros((2, 64, 2304), dtype=torch.float16)
            tok[0, 0] = 1
            file = root / 'conditioning.safetensors'
            save_file(dict(tokens=tok, mask=tok[..., 0].bool(), pool=tok[:, 0].float()), file)
            manifest = root / 'conditioning.json'
            manifest.write_text(json.dumps(dict(revision=fixture.REVISION, strings=['x', ''], sha256=bench.digest(file))))
            pin = bench.digest(manifest)
            tensors = fixture.import_conditioning(root, pin, ['', 'x'])
            fixture.check_encoding(tensors, ['', 'x'])
            self.assertEqual(tensors[0][1, 0, 0], 1.)
            with self.assertRaises(ValueError):
                fixture.import_conditioning(root, pin, ['', 'y'])
            with self.assertRaises(ValueError):
                fixture.import_conditioning(root, '0'*64, ['', 'x'])
            file.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                fixture.import_conditioning(root, pin, ['', 'x'])

    def test_empty_prompt_only_and_right_padding(self):
        tokens = torch.zeros((2, 64, 2304), dtype=torch.float16)
        tokens[1, :2] = 1
        mask = tokens[..., 0].bool()
        pool = tokens[:, 0].float()
        def check(names=('', 'caption')):
            fixture.check_encoding((tokens, mask, pool), names)
        check()
        for names in (('other', 'caption'), ('caption', ''), ('', '')):
            with self.assertRaises(ValueError):
                check(names)
        for tensor, index in ((mask, (0, 0)), (pool, (0, 0)), (tokens, (0, 1, 0)), (tokens, (1, 2, 0))):
            tensor[index] = 1
            with self.assertRaises(ValueError):
                check()
            tensor[index] = 0
        tokens[1].zero_()
        pool[1].zero_()
        with self.assertRaisesRegex(ValueError, 'token states'):
            check()
        mask[1].zero_()
        with self.assertRaisesRegex(ValueError, 'mask'):
            check()
        mask[1, [0, 2]] = True
        tokens[1, [0, 2]] = 1
        pool[1] = 1
        with self.assertRaisesRegex(ValueError, 'mask'):
            check()
