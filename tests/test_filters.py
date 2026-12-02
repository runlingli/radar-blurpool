import unittest

import torch

from src.filters import highpass, lowpass


class FilterTests(unittest.TestCase):
    def test_constant_image_has_no_residual(self):
        x = torch.full((2, 1, 32, 32), 0.6)
        self.assertTrue(torch.allclose(lowpass(x, 2), x, atol=1e-6))
        self.assertLess(highpass(x, 2).abs().max().item(), 1e-6)

    def test_reconstruction_keeps_signed_detail(self):
        x = torch.zeros(1, 1, 32, 32)
        x[..., 16, 16] = 1
        low, high = lowpass(x, 1), highpass(x, 1)
        self.assertEqual(low.shape, x.shape)
        self.assertEqual(low.dtype, x.dtype)
        self.assertTrue(torch.allclose(low + high, x, atol=1e-7))
        self.assertLess(high.min().item(), 0)
        self.assertGreater(high.max().item(), 0)

    def test_blur_suppresses_fine_stripes(self):
        x = torch.tensor([0., 1.] * 16).expand(1, 1, 32, 32).clone()
        self.assertLess(lowpass(x, 1).std().item(), x.std().item() / 10)

    def test_zero_and_invalid_sigma(self):
        x = torch.rand(1, 1, 32, 32)
        self.assertTrue(torch.equal(lowpass(x, 0), x))
        self.assertEqual(highpass(x, 0).abs().sum().item(), 0)
        for sigma in (-1, float('nan'), float('inf'), 20):
            with self.assertRaises(ValueError):
                lowpass(x, sigma)


if __name__ == '__main__':
    unittest.main()
