import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from auditory_model.src.utils.helpers import erb_space


class TestERBSpace:
    """Test suite for erb_space function."""

    def test_basic_functionality(self):
        """Test basic functionality with typical audio frequency range."""
        frequencies = erb_space(20, 20000, 10)

        assert len(frequencies) == 10
        assert frequencies[0] == pytest.approx(20, rel=1e-10)
        assert frequencies[-1] == pytest.approx(20000, rel=1e-10)
        # Monotonically increasing
        assert np.all(np.diff(frequencies) > 0)

    def test_single_channel(self):
        """Test with single channel - should return f_min."""
        frequencies = erb_space(100, 8000, 1)
        assert len(frequencies) == 1
        assert frequencies[0] == pytest.approx(100, rel=1e-10)

    def test_two_channels(self):
        """Test with two channels - should return f_min and f_max."""
        frequencies = erb_space(200, 4000, 2)
        assert len(frequencies) == 2
        assert frequencies[0] == pytest.approx(200, rel=1e-10)
        assert frequencies[1] == pytest.approx(4000, rel=1e-10)

    def test_monotonic_increasing(self):
        """Test that frequencies are monotonically increasing."""
        frequencies = erb_space(50, 16000, 20)
        differences = np.diff(frequencies)
        assert np.all(differences > 0), "Frequencies should be monotonically increasing"

    def test_erb_spacing_properties(self):
        """Test that ERB spacing is approximately linear in ERB domain."""
        frequencies = erb_space(100, 10000, 10)

        # Convert back to ERB scale
        erb_values = 21.4 * np.log10(4.37 * frequencies / 1000 + 1)
        erb_differences = np.diff(erb_values)

        # ERB differences should be approximately equal (linear spacing)
        assert_allclose(erb_differences, erb_differences[0], rtol=1e-10)

    def test_edge_cases_low_frequencies(self):
        """Test with very low frequencies."""
        frequencies = erb_space(1, 100, 5)
        assert len(frequencies) == 5
        assert frequencies[0] == pytest.approx(1, rel=1e-10)
        assert frequencies[-1] == pytest.approx(100, rel=1e-10)

    def test_edge_cases_high_frequencies(self):
        """Test with very high frequencies."""
        frequencies = erb_space(10000, 24000, 3)
        assert len(frequencies) == 3
        assert frequencies[0] == pytest.approx(10000, rel=1e-10)
        assert frequencies[-1] == pytest.approx(24000, rel=1e-10)

    def test_narrow_frequency_range(self):
        """Test with narrow frequency range."""
        frequencies = erb_space(1000, 1100, 11)
        assert len(frequencies) == 11
        assert frequencies[0] == pytest.approx(1000, rel=1e-10)
        assert frequencies[-1] == pytest.approx(1100, rel=1e-10)
        assert np.all(np.diff(frequencies) > 0)

    def test_wide_frequency_range(self):
        """Test with very wide frequency range."""
        frequencies = erb_space(1, 48000, 100)
        assert len(frequencies) == 100
        assert frequencies[0] == pytest.approx(1, rel=1e-10)
        assert frequencies[-1] == pytest.approx(48000, rel=1e-10)

    def test_typical_audio_ranges(self):
        """Test with typical audio processing frequency ranges."""
        # Human hearing range
        frequencies = erb_space(20, 20000, 40)
        assert len(frequencies) == 40
        assert frequencies[0] == pytest.approx(20, rel=1e-10)
        assert frequencies[-1] == pytest.approx(20000, rel=1e-10)

        # Speech range
        frequencies = erb_space(80, 8000, 20)
        assert len(frequencies) == 20
        assert frequencies[0] == pytest.approx(80, rel=1e-10)
        assert frequencies[-1] == pytest.approx(8000, rel=1e-10)

    def test_output_type_and_shape(self):
        """Test output type and shape."""
        frequencies = erb_space(100, 8000, 15)
        assert isinstance(frequencies, np.ndarray)
        assert frequencies.shape == (15,)
        assert frequencies.dtype == np.float64

    def test_inverse_relationship(self):
        """Test that the ERB transformation and its inverse are consistent."""
        f_min, f_max = 100, 8000
        frequencies = erb_space(f_min, f_max, 10)

        # Forward transformation to ERB
        erb_values = 21.4 * np.log10(4.37 * frequencies / 1000 + 1)

        # Inverse transformation back to Hz
        reconstructed_freq = 1000 * ((10 ** (erb_values / 21.4)) - 1) / 4.37

        # Should match original frequencies
        assert_allclose(frequencies, reconstructed_freq, rtol=1e-14)

    def test_mathematical_properties(self):
        """Test mathematical properties of ERB scale."""
        frequencies = erb_space(100, 4000, 50)

        # All frequencies should be positive
        assert np.all(frequencies > 0)

        # No NaN or inf values
        assert np.all(np.isfinite(frequencies))

        # No duplicate values (strictly increasing)
        assert len(np.unique(frequencies)) == len(frequencies)

    def test_parameter_validation_edge_cases(self):
        """Test edge cases for parameter values."""
        # Very small frequency values
        frequencies = erb_space(0.1, 1, 3)
        assert len(frequencies) == 3
        assert np.all(np.isfinite(frequencies))

        # Large number of channels
        frequencies = erb_space(100, 8000, 1000)
        assert len(frequencies) == 1000
        assert frequencies[0] == pytest.approx(100, rel=1e-10)
        assert frequencies[-1] == pytest.approx(8000, rel=1e-10)

    def test_consistency_across_calls(self):
        """Test that function returns consistent results across multiple calls."""
        params = (440, 8000, 25)
        freq1 = erb_space(*params)
        freq2 = erb_space(*params)

        assert_array_equal(freq1, freq2)

    def test_erb_scale_formula_validation(self):
        """Validate the ERB scale formula implementation."""
        # Test against known ERB values for specific frequencies
        # ERB(f) = 21.4 * log10(4.37 * f/1000 + 1)

        test_freq = 1000  # 1 kHz
        expected_erb = 21.4 * np.log10(4.37 * test_freq / 1000 + 1)

        # Use erb_space to generate a single frequency close to 1kHz
        frequencies = erb_space(test_freq, test_freq, 1)
        computed_erb = 21.4 * np.log10(4.37 * frequencies[0] / 1000 + 1)

        assert computed_erb == pytest.approx(expected_erb, rel=1e-14)

    def test_erb_formula_properties(self):
        """Test properties of the ERB formula itself."""
        # Test frequency of 0 Hz (edge case)
        erb_0 = 21.4 * np.log10(4.37 * 0 / 1000 + 1)
        assert erb_0 == pytest.approx(0, abs=1e-10)

        # Test that ERB increases with frequency
        freqs = np.array([100, 1000, 10000])
        erb_values = 21.4 * np.log10(4.37 * freqs / 1000 + 1)
        assert np.all(np.diff(erb_values) > 0)
