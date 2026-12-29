import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "files"))
import frozen


def nearest(value, grid):
    """Round to the closest entry; a tie goes to the entry with an even position, as IEEE does."""
    distance = [abs(value - g) for g in grid]
    best = min(distance)
    choices = [i for i, d in enumerate(distance) if d == best]
    return grid[next((i for i in choices if i % 2 == 0), choices[0])]


E4M3 = [m * 2.0**-9 for m in range(8)] + [(1 + m / 8) * 2.0**(e - 7) for e in range(1, 16) for m in range(8) if (e, m) != (15, 7)]


class FrozenTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_scales_are_the_next_power_of_two(self):
        x = torch.tensor([1.0, 1.0000001, 0.5, 0.75, 2.0**-126, 3e-7, 448 / 448, 449 / 448])
        self.assertEqual(frozen.scale_of_two(x).tolist(), [1.0, 2.0, 0.5, 1.0, 2.0**-126, 2.0**-21, 1.0, 2.0])

    def test_fp8_matches_a_slow_direct_version(self):
        x = torch.cat([torch.randn(6, 32), torch.randn(6, 32) * 1e-6, torch.zeros(1, 32), torch.full((1, 32), 448.0)]).bfloat16()
        for row, got in zip(x.tolist(), frozen.fp8(x).tolist()):
            largest, scale = max(max(map(abs, row)), 1e-4), 2.0**-60
            while scale * 448 < largest:
                scale *= 2
            want = [(1 if v >= 0 else -1) * nearest(min(abs(v) / scale, 448), E4M3) * scale for v in row]
            self.assertEqual(got, want)

    def test_fp4_matches_a_slow_direct_version(self):
        ties = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5, 6] * 4)
        x = torch.cat([torch.randn(8, 32), ties[None], -ties[None], torch.zeros(1, 32)]).bfloat16()
        for row, got in zip(x.tolist(), frozen.fp4(x, 32, "e8m0").tolist()):
            largest, scale = max(max(map(abs, row)), 6 * 2.0**-126), 2.0**-126
            while scale * 6 < largest:
                scale *= 2
            self.assertEqual(got, [(1 if v >= 0 else -1) * nearest(abs(v) / scale, frozen.LEVELS) * scale for v in row])
        for row, got in zip(x.unflatten(-1, (2, 16)).flatten(0, 1).tolist(), frozen.fp4(x, 16, "e4m3").unflatten(-1, (2, 16)).flatten(0, 1).tolist()):
            scale = nearest(torch.tensor(max(max(map(abs, row)), 6 * 2.0**-9) / 6, dtype=torch.float32).item(), E4M3)
            want = [(1 if v >= 0 else -1) * nearest(min(abs(v) / scale, 6), frozen.LEVELS) * scale for v in row]
            torch.testing.assert_close(torch.tensor(got), torch.tensor(want), rtol=1e-2, atol=1e-6)

    def test_rounding_passes_gradients_straight_through(self):
        for rounding in (frozen.fp8, lambda x: frozen.fp4(x, 16, "e4m3")):
            x, seed = torch.randn(3, 64, dtype=torch.bfloat16, requires_grad=True), torch.randn(3, 64, dtype=torch.bfloat16)
            rounding(x).backward(seed)
            self.assertTrue(torch.equal(x.grad, seed))

    def test_every_released_weight_value_unpacks_exactly(self):
        codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
        codes = torch.where(codes.float().isfinite(), codes.float(), 0).to(torch.float8_e4m3fn).repeat(32, 1)
        scales = torch.exp2(torch.arange(-20, -12).float()).to(torch.float8_e8m0fnu)[None]
        want = codes.double() * scales.double().repeat_interleave(32, 1)
        self.assertTrue(torch.equal(frozen.unpack_fp8(codes, scales).double(), want))
        packed = torch.arange(256, dtype=torch.uint8).view(1, 256).view(torch.int8)
        scale = torch.exp2(torch.arange(-16, 0).float()).to(torch.float8_e8m0fnu)[None]
        got = frozen.unpack_fp4(packed, scale)[0].double()
        level = lambda code: (-1 if code & 8 else 1) * frozen.LEVELS[code & 7]
        want = [level(half) * 2.0**(-16 + (2 * byte + side) // 32) for byte in range(256) for side, half in enumerate((byte & 15, byte >> 4))]
        self.assertEqual(got.tolist(), want)

    def test_expert_gradient_matches_an_ordinary_layer(self):
        packed = torch.randint(-128, 128, (40, 32), dtype=torch.int8)
        scale = torch.exp2(torch.randint(-6, 0, (40, 2)).float()).to(torch.float8_e8m0fnu)
        x, seed = torch.randn(5, 64, dtype=torch.bfloat16, requires_grad=True), torch.randn(5, 40, dtype=torch.bfloat16)
        y = frozen.ExpertLinear.apply(x, packed, scale)
        y.backward(seed)
        weight = frozen.unpack_fp4(packed, scale)
        self.assertTrue(torch.equal(y, x @ weight.T))
        self.assertTrue(torch.equal(x.grad, seed @ weight))

    def test_a_merged_adapter_is_saved_as_it_was_trained(self):
        weight = torch.randn(2, 8, 16).bfloat16()
        a, b = torch.randn(2, 4, 16, requires_grad=True), torch.randn(2, 8, 4, requires_grad=True)
        merged = frozen.merge(weight, a, b)
        self.assertEqual(merged.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(merged, (weight.float() + 2 * b @ a).bfloat16()))
        merged.float().sum().backward()
        torch.testing.assert_close(b.grad, 2 * torch.ones(2, 8, 16) @ a.detach().mT)


if __name__ == "__main__":
    unittest.main()
