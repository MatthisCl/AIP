from types import MappingProxyType
from typing import Union

import numpy as np
import numpy.testing as npt
import pytest
import unittest
from scipy.interpolate import PchipInterpolator


class ISO226:
    """
    ISO-226 equal-loudness contours.
    """

    reference = MappingProxyType({
        "frequencies": (
            20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
            200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0,
            1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0,
            10000.0, 12500.0,
        ),
        "alpha": (
            0.532, 0.506, 0.480, 0.455, 0.432, 0.409, 0.387, 0.367, 0.349,
            0.330, 0.315, 0.301, 0.288, 0.276, 0.267, 0.259, 0.253, 0.250,
            0.246, 0.244, 0.243, 0.243, 0.243, 0.242, 0.242, 0.245, 0.254,
            0.271, 0.301,
        ),
        "l_u": (
            -31.6, -27.2, -23.0, -19.1, -15.9, -13.0, -10.3, -8.1, -6.2,
            -4.5, -3.1, -2.0, -1.1, -0.4, 0.0, 0.3, 0.5, 0.0, -2.7, -4.1,
            -1.0, 1.7, 2.5, 1.2, -2.1, -7.1, -11.2, -10.7, -3.1,
        ),
        "t_f": (
            78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9,
            14.4, 11.4, 8.6, 6.2, 4.4, 3.0, 2.2, 2.4, 3.5, 1.7, -1.3,
            -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
        ),
    })

    def __init__(self, phon: Union[int, float]) -> None:
        if phon < 0:
            raise ValueError("Phon values of less than 0 are invalid")
        elif phon > 90:
            raise ValueError("Phon values of greater than 90 are invalid")

        self._phon = phon

        freqs = np.array(self.reference["frequencies"] + (20000.0,))
        alpha = np.array(self.reference["alpha"] + (self.reference["alpha"][0],))
        l_u = np.array(self.reference["l_u"] + (self.reference["l_u"][0],))
        t_f = np.array(self.reference["t_f"] + (self.reference["t_f"][0],))

        self._alpha = PchipInterpolator(freqs, alpha)
        self._lu = PchipInterpolator(freqs, l_u)
        self._tf = PchipInterpolator(freqs, t_f)

    def __call__(self, frequencies: Union[np.ndarray, float]) -> np.ndarray:
        freqs = np.asarray(frequencies)
        out = np.zeros(freqs.shape)

        if np.any(freqs < 20.0):
            raise ValueError("Frequencies below 20 Hz are invalid.")
        elif np.any(freqs > 20000.0):
            raise ValueError("Frequencies above 20 kHz are invalid.")

        for i, f in np.ndenumerate(freqs):
            alpha_f = self._alpha(f)
            lu_f = self._lu(f)
            tf_f = self._tf(f)

            a_f = 0.00447 * ((10.0 ** (0.025 * self._phon)) - 1.15) + (
                (0.4 * (10.0 ** ((tf_f + lu_f) / 10.0 - 9.0))) ** alpha_f
            )

            out[i] = (10.0 / alpha_f) * np.log10(a_f) - lu_f + 94.0

        return out


class TestISO226(unittest.TestCase):

    def test_1khz(self):
        for phon in range(0, 91, 10):
            npt.assert_allclose(ISO226(phon)(1e3), phon, atol=0.02)

    def test_ndarray(self):
        f = (np.random.random_sample((100, 100)) * 19980) + 20
        spl = ISO226(20)(f)
        self.assertSequenceEqual(f.shape, spl.shape)
        self.assertTrue(np.all(spl > 0))
        self.assertTrue(np.all(spl < 100))

    def test_reference_values(self):
        f = [63, 80, 100]
        expected = [66.20, 61.22, 56.76]
        result = [ISO226(30)(i) for i in f]
        self.assertTrue(np.allclose(result, expected, atol=0.01))


if __name__ == "__main__":
    pytest.main([__file__])
