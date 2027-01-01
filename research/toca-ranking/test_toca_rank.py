"""CPU tests for the exact score directions, masks, reuse history and row isolation."""
import math
import torch
from toca_rank import attention_terms, rank


def test_mass_and_text_mask():
    q = torch.ones(1, 1, 2, 1)
    mass, entropy = attention_terms(q, torch.tensor([[[[math.log(3.)], [0.]]]]), q,
                                    torch.tensor([[[[0.], [0.], [20.]]]]), torch.tensor([[True, True, False]]))
    torch.testing.assert_close(mass, torch.tensor([[1.5, 0.5]]))
    torch.testing.assert_close(entropy, torch.full_like(entropy, math.log(2)))


def test_tile_ties_and_frequency():
    one = torch.ones(2, 256)
    zero = torch.zeros_like(one)
    ids, age = rank(one, zero, zero)
    assert ids[0, :64].tolist() == [i for i in range(256) if i % 2 == 0 and (i // 16) % 2 == 0]
    assert ids.shape == (2, 168) and age.sum().item() == 176
    assert age.gather(1, ids).sum() == 0
    again, _ = rank(one, zero, age)
    assert age.gather(1, again).sum() == 176
    zero[0, -1] = 2.
    changed, _ = rank(one, zero, age)
    assert changed[0, 0] == 255 and torch.equal(changed[1], again[1])
