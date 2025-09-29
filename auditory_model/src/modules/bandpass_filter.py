from typing import Any, Literal
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt

from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.utils.wav_validator import WaveFileHolder
from auditory_model.src.utils.filter import apply_butterworth_filter

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class BandpassFilterBankModule(AuditoryModule):
    num_filters: int = 30
    min_freq: float = 100.0
    max_freq: float = 8000.0
    output_path: str

    module_name: Literal["band_pass_filter"] = "band_pass_filter"

    def process(self, input: Any, context_helper: "RunContextHelper"):
        assert isinstance(input, WaveFileHolder), "Input must be WaveFileHolder"
        fs = context_helper.sampling_rate

        y, sr = input.load_librosa(fs)
        assert sr == fs, (
            "Sampling rate mismatch: input audio must match context sampling rate"
        )

        # Log-spaced center frequencies
        center_freqs = np.logspace(
            np.log10(self.min_freq), np.log10(self.max_freq), self.num_filters
        )
        bandwidth = center_freqs[1:] - center_freqs[:-1]  # spacing
        bandwidth = np.append(bandwidth, bandwidth[-1])  # replicate last spacing

        filtered_outputs = []
        for i, f_center in enumerate(center_freqs):
            f_low = max(self.min_freq, f_center - bandwidth[i] / 2)
            f_high = min(self.max_freq, f_center + bandwidth[i] / 2)
            filtered = apply_butterworth_filter(
                signal=y,
                fs=sr,
                btype="bandpass",
                cutoff=[f_low, f_high],
            )
            filtered_outputs.append(filtered)

        # Stack into (num_filters, time) matrix
        filterbank_output = np.stack(filtered_outputs)

        # Optional: Convert to energy/power
        power_output = np.square(np.clip(filterbank_output, -1e3, 1e3))  # safer

        # Plot the result
        plt.figure(figsize=(10, 6))
        plt.imshow(
            10 * np.log10(power_output + 1e-10),
            aspect="auto",
            origin="lower",
            extent=[0, len(y) / sr, self.min_freq, self.max_freq],
            interpolation="nearest",
        )
        plt.colorbar(label="Power (dB)")
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency (Hz)")
        plt.title("Bandpass Filter Bank Output (Cochlear Model)")
        plt.tight_layout()

        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()
        print(f"Bandpass filter bank plot saved to {self.output_path}")

        return power_output


class ScipyBandpassFilterBankModule(AuditoryModule):
    num_filters: int = 30
    min_freq: float = 100.0
    max_freq: float = 8000.0
    output_path: str

    module_name: Literal["scipy_band_pass_filter"] = "scipy_band_pass_filter"

    def _butter_bandpass_sos(self, lowcut, highcut, fs, order=4):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
        return sos

    def process(self, input: Any, context_helper: "RunContextHelper"):
        assert isinstance(input, WaveFileHolder), "Input must be WaveFileHolder"
        y, sr = input.load_librosa()

        center_freqs = np.logspace(
            np.log10(self.min_freq), np.log10(self.max_freq), self.num_filters
        )
        bandwidth = center_freqs[1:] - center_freqs[:-1]
        bandwidth = np.append(bandwidth, bandwidth[-1])

        filtered_outputs = []
        for i, f_center in enumerate(center_freqs):
            f_low = max(self.min_freq, f_center - bandwidth[i] / 2)
            f_high = min(self.max_freq, f_center + bandwidth[i] / 2)
            filtered = apply_butterworth_filter(
                signal=y,
                fs=sr,
                btype="bandpass",
                cutoff=[f_low, f_high],
                method="sosfilt",
            )
            filtered_outputs.append(filtered)

        filterbank_output = np.stack(filtered_outputs)
        power_output = np.square(np.clip(filterbank_output, -1e3, 1e3))

        plt.figure(figsize=(10, 6))
        plt.imshow(
            10 * np.log10(power_output + 1e-10),
            aspect="auto",
            origin="lower",
            extent=[0, len(y) / sr, self.min_freq, self.max_freq],
            interpolation="nearest",
        )
        plt.colorbar(label="Power (dB)")
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency (Hz)")
        plt.title("Scipy Bandpass Filter Bank Output (Cochlear Model)")
        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()
        print(f"Scipy bandpass filter bank plot saved to {self.output_path}")
        return power_output
