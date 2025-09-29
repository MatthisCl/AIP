from typing import Any, Literal
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.utils.wav_validator import WaveFileHolder
import scipy.signal

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class SpectrogramModule(AuditoryModule):
    output_path: str
    module_name: Literal["spectrogram"] = "spectrogram"

    def process(self, input: Any, context_helper: "RunContextHelper"):
        assert isinstance(input, WaveFileHolder), "Input must be WaveFileHolder"
        fs = context_helper.sampling_rate

        y, sr = input.load_librosa(fs)
        assert sr == fs, (
            "Sampling rate mismatch: input audio must match context sampling rate"
        )
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)

        plt.figure(figsize=(10, 4))
        librosa.display.specshow(S_dB, sr=sr, x_axis="time", y_axis="mel")
        plt.colorbar(format="%+2.0f dB")
        plt.title("Mel-frequency spectrogram")
        plt.tight_layout()

        plt.savefig(context_helper.get_base_file_path(self.output_path))
        print(f"Spectrogram saved to {self.output_path}")
        return S


class ScipySpectrogramModule(AuditoryModule):
    output_path: str
    module_name: Literal["scipy_spectrogram"] = "scipy_spectrogram"

    def process(self, input: Any, context_helper: "RunContextHelper"):
        sr = context_helper.sampling_rate
        x = input
        # Used in previous spectrogram implementation
        win = ("hann",)
        HOP_SIZE = 256
        N_FFT = 1024
        SFT = scipy.signal.ShortTimeFFT.from_window(win, sr, N_FFT, HOP_SIZE)
        Sxx = SFT.spectrogram(x)
        Sxx_dB = 10 * np.log10(Sxx + 1e-10)

        plt.figure(figsize=(10, 4))

        # Calculate the frequency values for each bin
        freqs = np.fft.rfftfreq(N_FFT, d=1 / sr)

        # Plot the spectrogram with the correct frequency axis
        plt.pcolormesh(Sxx_dB, shading="gouraud")
        plt.ylabel("Frequency (Hz)")
        plt.xlabel("Time (s)")
        plt.title("Scipy Linear-Frequency Spectrogram")
        plt.colorbar(label="Power (dB)")

        # Set the y-axis ticks to correspond to the frequency values
        plt.yticks(np.arange(0, len(freqs), step=50), np.round(freqs[::50], 2))

        # Calculate time values for x-axis
        total_time = len(x) / sr
        time_ticks = np.linspace(0, total_time, 10)  # 10 evenly spaced time points
        time_indices = ((time_ticks / total_time) * Sxx_dB.shape[1]).astype(
            int
        )  # Convert to frame indices

        # Set x-axis ticks to correspond to time values
        plt.xticks(time_indices, [f"{t:.2f}" for t in time_ticks])
        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        context_helper.log(f"Scipy spectrogram saved to {self.output_path}")
        return x
