import unittest

import numpy as np

from src.frequency import class_average, radial_spectrum


class FrequencyTests(unittest.TestCase):
    def test_constant_image_has_no_power_after_centering(self):
        frequencies, power = radial_spectrum(np.ones((2, 32, 32)))
        self.assertTrue(np.all(power == 0))
        self.assertTrue(np.all((frequencies > 0) & (frequencies < 0.5)))

    def test_sinusoid_peak_and_amplitude(self):
        row = np.cos(2 * np.pi * 8 * np.arange(64) / 64)
        images = np.broadcast_to(row, (1, 64, 64))
        frequencies, power = radial_spectrum(images, window=False)
        self.assertLess(abs(frequencies[power[0].argmax()] - 8 / 64), 1 / 64)
        _, doubled = radial_spectrum(2 * images, window=False)
        np.testing.assert_allclose(doubled, 4 * power)

    def test_classes_have_equal_weight(self):
        values = np.array([[1., 2.], [1., 2.], [5., 6.]])
        np.testing.assert_allclose(class_average(values, [0, 0, 1]), [3, 4])


if __name__ == '__main__':
    unittest.main()
