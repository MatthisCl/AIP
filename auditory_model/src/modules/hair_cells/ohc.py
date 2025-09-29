from typing import Literal, TYPE_CHECKING
import numpy as np
import numba
import matplotlib.pyplot as plt
import json
import warnings

from auditory_model.src.utils.helpers import center_frequencies_glasberg
from auditory_model.src.modules.base import AuditoryModule

from scipy.interpolate import RBFInterpolator

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper

# Type hint for gain model selection
GainModelType = Literal[
    "gaussian",
    "asymmetric_gaussian",
    "iso_approximation",
    "piecewise",
    "fitted_hearing_threshold",
    "fitted_iso226",
]


@numba.njit
def max_pool_per_channel_numba(amplitudes, step_size):
    n_channels, n_samples = amplitudes.shape
    output = np.empty_like(amplitudes)

    for ch in range(n_channels):
        step = step_size[ch]
        if step < 1:
            step = 1
        start = 0
        while start < n_samples:
            end = start + step
            if end > n_samples:
                end = n_samples
            max_val = np.max(amplitudes[ch, start:end])
            output[ch, start:end] = max_val
            start += step

    return output


class OHCModule(AuditoryModule):
    """
    Simulates the nonlinear amplification behavior of Outer Hair Cells (OHCs)
    in the cochlea. OHCs are known to amplify soft sounds more than loud ones,
    effectively compressing the input signal to enhance the dynamic range of hearing.

    Current Implementation using gain_model fitted_iso226.
    This effect is modeled using a frequency and loudness dependent scaling factors.
    The factors are precomuted for certain values and per runtime, the exact scaling is
    linear interpolated between those precalculated ones.

    Deprecated versions using old gain_model modi:
    This effect is modeled using a power-law compression function:
        output = alpha * input^compression_rate
    where:
        - alpha controls the overall gain,
        - compression_rate (typically < 1) controls the nonlinearity (e.g., 0.3 for biological plausibility).


    References:
    - Meddis, R. (1990). Simulation of auditory-neural transduction: Further studies.
    """

    compression_rate: float = 0.3
    noise_threshold: float = 0.1
    """Scales the input gain with input / (input + noise_threshold)"""
    plot_channel: int = 7
    plot_channels: list[int] = [1, 7, 8]
    plot_time_window: float = 0.001

    # Frequency-dependent gain parameters
    gain_model: GainModelType = "asymmetric_gaussian"
    """
    Selects the frequency-dependent gain model:
    - "gaussian": Simple Gaussian peak around f_peak
    - "asymmetric_gaussian": Asymmetric Gaussian with different left/right slopes  
    - "iso_approximation": Approximation based on ISO 226 equal-loudness curves
    - "piecewise": Piecewise model with distinct frequency regions
    """

    # Gaussian model parameters
    f_peak: float = 3500.0
    """Peak frequency for Gaussian models (Hz)"""
    sigma: float = 1500.0
    """Standard deviation for simple Gaussian model (Hz)"""
    gain_max: float = 3.0
    """Maximum gain factor"""
    gain_function_path: str
    """Path of indicudual fitted gain function"""

    # Asymmetric Gaussian parameters
    sigma_left: float = 2000.0
    """Standard deviation for frequencies below f_peak (Hz) - typically steeper"""
    sigma_right: float = 3000.0
    """Standard deviation for frequencies above f_peak (Hz) - typically more gradual"""

    module_name: Literal["ohc_module"] = "ohc_module"
    output_path: str

    """
    Frequency gain functions based on ISO 226 standard: https://sengpielaudio.com/Acoustics226-2003.pdf
    All functions hace same input and output:
    Args:
            center_freqs: Array of center frequencies for each channel (Hz)
            
        Returns:
            Array of gain values for each frequency channel
    """

    def frequency_dependent_gain_fitted_function(
        self, center_freqs: np.ndarray
    ) -> np.ndarray:
        """
        Own fitted function. See script ohc_gain_fitting/fit_gain_function.py.
        """
        poly_coeffs = np.load(self.gain_function_path).tolist()
        return np.power(10, np.polyval(poly_coeffs, np.log10(center_freqs)))

    def frequency_dependent_gain_gaussian(self, center_freqs: np.ndarray) -> np.ndarray:
        """
        Simple Gaussian frequency-dependent gain model.
        """
        return self.gain_max * np.exp(
            -0.5 * ((center_freqs - self.f_peak) / self.sigma) ** 2
        )

    def frequency_dependent_gain_asymmetric_gaussian(
        self, center_freqs: np.ndarray
    ) -> np.ndarray:
        """
        Asymmetric Gaussian frequency-dependent gain model.
        Uses different standard deviations for frequencies below and above the peak,
        better matching the asymmetric shape of ISO 226 equal-loudness curves.
        """
        gain = np.zeros_like(center_freqs)
        left_mask = center_freqs <= self.f_peak
        right_mask = center_freqs > self.f_peak

        # Left side (lower frequencies) - typically steeper rolloff
        gain[left_mask] = self.gain_max * np.exp(
            -0.5 * ((center_freqs[left_mask] - self.f_peak) / self.sigma_left) ** 2
        )

        # Right side (higher frequencies) - typically more gradual rolloff
        gain[right_mask] = self.gain_max * np.exp(
            -0.5 * ((center_freqs[right_mask] - self.f_peak) / self.sigma_right) ** 2
        )

        return gain

    def frequency_dependent_gain_iso_approximation(
        self, center_freqs: np.ndarray
    ) -> np.ndarray:
        """
        ISO 226 equal-loudness curve approximation for frequency-dependent gain.
        Based on simplified analytical form of the ISO 226 standard.
        """
        f = np.array(center_freqs)

        # Approximate equal-loudness curve shape components
        c1 = 3.64 * (f / 1000) ** (-0.8)
        c2 = 6.5 * np.exp(-0.6 * (f / 1000 - 3.3) ** 2)
        c3 = 0.001 * (f / 1000) ** 4

        # Combine components to form weight curve
        weight = -(c1 - c2 + c3)

        # Normalize and convert to gain
        weight_norm = weight - np.min(weight)
        gain = (weight_norm / np.max(weight_norm)) * self.gain_max

        return np.maximum(gain, 0.1)  # Minimum gain floor

    def frequency_dependent_gain_piecewise(
        self, center_freqs: np.ndarray
    ) -> np.ndarray:
        """
        Piecewise frequency-dependent gain model based on ISO 226 characteristics.
        Divides the frequency spectrum into regions with different behaviors:
        - Low frequencies: Steep rolloff below 200Hz
        - Mid-low: Gradual rise from 200Hz to 1kHz
        - Peak region: Parabolic peak from 1kHz to 6kHz
        - High frequencies: Exponential rolloff above 6kHz
        """
        gain = np.ones_like(center_freqs)

        # Low frequency rolloff (steep below 200Hz)
        low_mask = center_freqs < 200
        gain[low_mask] = 0.1 + 0.9 * (center_freqs[low_mask] / 200) ** 2

        # Mid-low frequency rise (200Hz - 1kHz)
        mid_low_mask = (center_freqs >= 200) & (center_freqs < 1000)
        gain[mid_low_mask] = 1.0 + 0.3 * np.log10(center_freqs[mid_low_mask] / 200)

        # Peak region (1kHz - 6kHz) - parabolic peak centered around f_peak
        peak_mask = (center_freqs >= 1000) & (center_freqs < 6000)
        gain[peak_mask] = self.gain_max * (
            1 - 0.15 * ((center_freqs[peak_mask] - self.f_peak) / 2000) ** 2
        )

        # High frequency rolloff (6kHz+)
        high_mask = center_freqs >= 6000
        gain[high_mask] = (
            self.gain_max
            * 0.85
            * np.exp(-0.5 * ((center_freqs[high_mask] - 6000) / 4000) ** 2)
        )

        return gain

    def get_frequency_dependent_gain(
        self, input: np.ndarray, center_freqs: np.ndarray
    ) -> np.ndarray:
        """
        Apply frequency-dependent gain based on the selected model.
        Modeltypes: [gaussian, asymetric_gaussian, iso_approximation, piecewise, fitted_hearing_threshold, fitted_sone]
        See different curve shapes for standard modi in /documentation/ohc_frequency_gain.png .
        Note most modeltypes are outdated for the following pipeline. Prefered one of the fitted functions is used.
        """
        if self.gain_model == "gaussian":
            return self.frequency_dependent_gain_gaussian(center_freqs)
        elif self.gain_model == "asymmetric_gaussian":
            return self.frequency_dependent_gain_asymmetric_gaussian(center_freqs)
        elif self.gain_model == "iso_approximation":
            return self.frequency_dependent_gain_iso_approximation(center_freqs)
        elif self.gain_model == "piecewise":
            return self.frequency_dependent_gain_piecewise(center_freqs)
        elif self.gain_model == "fitted_hearing_threshold":
            return self.frequency_dependent_gain_fitted_function(center_freqs)
        else:
            raise ValueError(f"Unknown gain model: {self.gain_model}")

    def get_scaling_coefficients(
        self,
        frequencies: np.ndarray,
        amplitudes: np.ndarray,
        context_helper: "RunContextHelper",
    ) -> np.ndarray:
        """
        Efficiently compute scaling coefficients for a 2D array of amplitudes using a precomputed RBF interpolator.

        Args:
            frequencies: 1D array of shape (n_channels,), same length as amplitudes.shape[1]
            amplitudes: 2D array of shape (n_channels, n_samples,)

        Returns:
            2D array of shape (n_channels, n_samples) with scaling coefficients
        """
        if amplitudes.shape[0] != frequencies.shape[0]:
            raise ValueError(
                "The number of channels in amplitudes must match the number of frequencies."
            )

        # TODO Could this reduce the amount of calls of the interpolation function? Is this faster?
        # This ensures that one amplitude cycle is scaled equaly to avoid artefacts and keep the shape of
        # a sinusoidal osscilation
        step_size = np.round(context_helper.sampling_rate / frequencies).astype(int)
        amplitudes = max_pool_per_channel_numba(amplitudes, step_size)

        # Load RBFInterpolator from saved data
        filepath_prefix = "ohc_gain_fitting/interpolator"

        points = np.load(filepath_prefix + "_points.npy")
        values = np.load(filepath_prefix + "_values.npy")
        with open(filepath_prefix + "_params.json", "r") as f:
            params = json.load(f)

        interpolator = RBFInterpolator(points, values, kernel=params["kernel"])

        # Compute log10 of frequencies and amplitudes
        log_frequencies = np.log10(frequencies)  # shape: (n_channels,)
        log_amplitudes = np.log10(
            np.maximum(amplitudes, 1e-15)
        )  # shape: (n_channels, n_samples)

        # Broadcast frequencies and combine with amplitudes
        n_channels, n_samples = amplitudes.shape

        # Make sure log_frequencies has shape (n_channels, 1)
        log_freqs_broadcasted = np.repeat(
            log_frequencies[:, np.newaxis], n_samples, axis=1
        )  # shape: (n_channels, n_samples)

        # Stack log-frequency and log-amplitude into shape (n_channels * n_samples, 2)
        target_points_flat = np.stack(
            [log_freqs_broadcasted.ravel(), log_amplitudes.ravel()], axis=-1
        )

        # Optimize interpolation with unique values
        # Find unique rows (2D points) and their mapping back to original positions
        unique_points, inverse_indices = np.unique(
            target_points_flat, axis=0, return_inverse=True
        )

        # Interpolate only the unique points
        unique_interpolated = interpolator(unique_points)  # shape: (n_unique_points,)

        # Map back to original shape using inverse indices
        interpolated_log_scalings = unique_interpolated[
            inverse_indices
        ]  # shape: (n_channels * n_samples,)

        scaling_factors = 10**interpolated_log_scalings
        scaling_factors_2d = scaling_factors.reshape(n_channels, n_samples)

        return scaling_factors_2d

    def plot_response_curve(
        self,
        signal: np.ndarray,
        compressed: np.ndarray,
        context_helper: "RunContextHelper",
    ):
        time_axis = np.arange(signal.shape[1]) / context_helper.sampling_rate
        time_window = self.plot_time_window
        num_samples = int(time_window * context_helper.sampling_rate)

        # Tab10 colormap
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.plot_channels)))

        plt.figure(figsize=(12, 8))

        # Original Signal subplot
        plt.subplot(2, 1, 1)
        max_val = 0
        for i, channel in enumerate(self.plot_channels):
            plt.plot(
                time_axis[:num_samples],
                signal[channel, :num_samples],
                label=f"Channel {channel}",
                linewidth=2,
                color=colors[i],
            )
            max_val = max(max_val, np.max(signal[channel, :num_samples]))

        plt.ylim(0, max_val)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title("Original Signal")
        plt.legend()
        plt.grid(True)

        # Compressed Signal subplot
        plt.subplot(2, 1, 2)
        max_val = 0
        for i, channel in enumerate(self.plot_channels):
            plt.plot(
                time_axis[:num_samples],
                compressed[channel, :num_samples],
                label=f"Channel {channel}",
                linewidth=2,
                color=colors[i],
            )
            max_val = max(max_val, np.max(compressed[channel, :num_samples]))

        plt.ylim(0, max_val)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title("Compressed Signal")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()

    def plot_compressed_distribution(
        self, compressed: np.ndarray, context_helper: "RunContextHelper"
    ):
        """
        Plots the amplitude distribution of the compressed signal.
        Includes min, max, and histograms for selected channels.
        """
        num_channels = compressed.shape[0]
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # Plot min, max, and mean amplitude for each channel
        min_vals = compressed.min(axis=1)
        max_vals = compressed.max(axis=1)
        mean_vals = compressed.mean(axis=1)

        channel_axis = np.arange(num_channels)

        axes[0].plot(channel_axis, min_vals, label="Min Amplitude", color="blue")
        axes[0].plot(channel_axis, max_vals, label="Max Amplitude", color="red")
        axes[0].plot(channel_axis, mean_vals, label="Mean Amplitude", color="green")
        axes[0].set_title("Amplitude Range per Channel")
        axes[0].set_xlabel("Channel Index")
        axes[0].set_ylabel("Amplitude")
        axes[0].legend()
        axes[0].grid(True)

        # Plot histogram for a subset of channels (e.g., 3 evenly spaced)
        selected_channels = self.plot_channels
        for idx in selected_channels:
            axes[1].hist(
                compressed[idx],
                bins=100,
                alpha=0.5,
                label=f"Channel {idx}",
                range=(0, 1),
            )

        axes[1].set_title("Amplitude Distribution (Histogram)")
        axes[1].set_xlabel("Amplitude")
        axes[1].set_ylabel("Frequency")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        filename = context_helper.get_base_file_path("distribution_" + self.output_path)
        plt.savefig(filename)
        plt.close()

    def process(
        self, input: np.ndarray, context_helper: "RunContextHelper"
    ) -> np.ndarray:
        # Frequency axis (ERB-scaled)
        center_freqs = center_frequencies_glasberg(
            context_helper.f_max, context_helper.f_min, input.shape[0]
        )
        context_helper.log(f"Using ohc mode: {self.gain_model}")

        if self.gain_model == "fitted_iso226":
            scaling_array = self.get_scaling_coefficients(
                center_freqs, input, context_helper
            )
            # Here db compression is already applied through the different scaling
            compressed = scaling_array * input
        else:
            warnings.warn(
                "This mode is deprecated for the following pipeline, use gain_model fitted_iso226 instead.",
                DeprecationWarning,
            )
            gain = self.get_frequency_dependent_gain(center_freqs)

            # Scale gainfactor to avoid introducing to much noise in good hearing range
            amplitude_per_channels = np.max(input, axis=1) - np.min(input, axis=1)

            # Because of compression the gain scaling can shift values in good hearing range
            # towards high values even without having a notable amplitude.
            # This scaling prevent this and only apply scaling where a notable amplitude occur.
            # Better would be to apply gain scaling first and then compression to avoid this.
            global_min = np.min(amplitude_per_channels)
            global_max = np.max(amplitude_per_channels)
            normalized = (amplitude_per_channels - global_min) / (
                global_max - global_min
            )
            gain_scaled_freq = np.maximum(normalized * gain, 1)[:, np.newaxis]
            gain_scaled = np.maximum(gain_scaled_freq, 1)

            # Apply frequency-dependent gain and power-law compression
            compressed = gain_scaled * np.power(input, self.compression_rate)

        if context_helper.should_save_plots():
            self.plot_response_curve(input, compressed, context_helper)
            self.plot_compressed_distribution(compressed, context_helper)

        return compressed
