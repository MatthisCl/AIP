from typing import Any, Literal, Optional
import numpy as np
import warnings
import matplotlib.pyplot as plt
from scipy import signal

from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.utils.helpers import center_frequencies_glasberg, erb_glasberg

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class GammatoneFilterbank(AuditoryModule):
    """
    Simulates cochlear processing using a gammatone filterbank.

    Transforms input audio into a multi-channel representation modeling
    basilar membrane vibrations at different frequency bands.
    """

    output_path: Optional[str] = None
    ir_duration: float = 0.1
    plot_channels: list[int] = [3, 7, 15]
    plot_time_window: float = 0.008

    module_name: Literal["gammatone_v1"] = "gammatone_v1"

    def process(self, input: Any, context_helper: "RunContextHelper") -> np.ndarray:
        # Get sampling rate and input signal
        sr = context_helper.sampling_rate
        y = input

        context_helper.log(f"\nProcessing input signal with sampling rate: {sr} Hz")
        context_helper.log(f"Raw input signal is of shape: {y.shape}")

        # Convert to mono if stereo
        if y.ndim > 1:
            context_helper.log(
                f"Input signal is stereo (dim is: {y.ndim}), converting to mono by averaging channels."
            )
            y = y.mean(axis=0)

        # ERB-based frequency distribution (as in the real cochlea)
        center_freqs = center_frequencies_glasberg(
            context_helper.f_max, context_helper.f_min, context_helper.num_channels
        )
        if context_helper.should_save_plots():
            self.plot_center_frequency_table(center_freqs, context_helper)

        context_helper.log(f"Simulate cochlea with {len(center_freqs)} channels")
        context_helper.log(
            f"Frequencyspectra: {center_freqs[0]:.1f} Hz - {center_freqs[-1]:.1f} Hz"
        )

        # Apply gammatone filterbank
        gammatone_output = self.gammatone_filterbank_vectorized(
            y,
            sr,
            center_freqs,
            ir_duration=self.ir_duration,
            context_helper=context_helper,
        )

        context_helper.log(f"Gammatone outputshape: {gammatone_output.shape}")

        time_axis = np.arange(gammatone_output.shape[1]) / sr
        if context_helper.should_save_plots():
            self._plot_gammatone_output(
                gammatone_output, time_axis, center_freqs, context_helper
            )

        context_helper.log(
            f"Raw gammatone output: {gammatone_output.shape[0]} channels, {gammatone_output.shape[1]} samples"
        )
        context_helper.log(
            f"Value range: {gammatone_output.min():.3f} to {gammatone_output.max():.3f}"
        )

        return gammatone_output

    def gammatone_filterbank_vectorized(
        self,
        signal_data: np.ndarray,
        fs: int,
        center_freqs: np.ndarray,
        context_helper: "RunContextHelper",
        order: int = 4,
        ir_duration: float = 0.1,
    ) -> np.ndarray:
        """
        Vectorizedgpt gammatone filter bank for better performance.

        Args:
            signal_data: Input signal
            fs: Sampling rate
            center_freqs: Array of center frequencies
            order: Filter order
            ir_duration: Duration of the impulse response
        """
        n_channels = len(center_freqs)
        n_samples = len(signal_data)

        context_helper.log(
            f"parameters for vectorized gammatone filterbank: Number of channels: {n_channels}, Number of samples: {n_samples}"
        )

        # Ir_length is the length of the impulse response, compute t with ir_duration
        ir_length = int(ir_duration * fs)
        t = np.arange(ir_length) / fs

        # Erb bandwidths for all channels, note that small center frequencies have larger relative bandwidths
        bandwidths = np.array([erb_glasberg(cf) for cf in center_freqs])
        context_helper.log(f"Bandwidths: {bandwidths}")

        # Convert to radiands per second by multiplying by 2 * pi (how quickly the impulse response decays).
        b_values = 2 * np.pi * bandwidths

        t_matrix = t[:, np.newaxis]  # (ir_length, 1)
        cf_matrix = center_freqs[np.newaxis, :]  # (1, n_channels)
        b_matrix = b_values[np.newaxis, :]  # (1, n_channels)

        # Compute all gammatone impulse responses
        gammatone_irs = (
            (t_matrix ** (order - 1))
            * np.exp(-b_matrix * t_matrix)
            * np.cos(2 * np.pi * cf_matrix * t_matrix)
        )

        for i in range(n_channels):
            if center_freqs[i] > context_helper.sampling_rate * 0.5:
                warnings.warn(
                    f"Center frequency {center_freqs[i]} Hz is above Nyquist frequency ({context_helper.sampling_rate * 0.5} Hz)."
                )
                gammatone_irs[:, i] = np.zeros(ir_length)

        # Plot gammatone impulse responses and save with context_helper
        if context_helper.should_save_plots():
            self.plot_gammatone_irs(
                gammatone_irs, context_helper, center_freqs, fs, ir_length
            )

        # Normalization to same energy across all channels, eg to avoid bias towards higher energy channels
        energies = np.sqrt(np.sum(gammatone_irs**2, axis=0))
        energies[energies == 0] = 1  # avoid division by zero
        gammatone_irs = gammatone_irs / energies[np.newaxis, :]

        for i in range(n_channels):
            context_helper.log(
                f"Impulse response min/max for channel {i + 1} (CF: {center_freqs[i]:.1f} Hz) are: {gammatone_irs[:, i].min():.3f} / {gammatone_irs[:, i].max():.3f}"
            )

        # Pad the input signal at the end to avoid boundary effects and manage delay
        padded_signal = np.pad(signal_data, (0, ir_length - 1), "constant")

        # Parallel convolution of the input signal with all gammatone impulse responses
        filtered_channels = np.zeros((n_channels, n_samples))

        for i in range(n_channels):
            if center_freqs[i] > 0.5 * context_helper.sampling_rate:
                gammatone_irs[:, i] = np.zeros(ir_length)
            else:
                # Use 'full' convolution and then truncate to manage the delay
                full_conv = signal.convolve(
                    padded_signal, gammatone_irs[:, i], mode="full"
                )
                filtered_channels[i] = full_conv[:n_samples]

        return filtered_channels

    def plot_gammatone_irs(
        self,
        gammatone_irs: np.ndarray,
        context_helper: "RunContextHelper",
        center_freqs: np.ndarray,
        fs: int,
        ir_length: int,
    ) -> None:
        plt.figure(figsize=(12, 8))

        # Normalize each impulse response (column) independently
        gammatone_irs = gammatone_irs / np.maximum(
            np.max(np.abs(gammatone_irs), axis=0, keepdims=True), 1e-12
        )

        # Sort channels by descending center frequency
        sorted_indices = np.argsort(center_freqs)[::-1]
        selected_indices = sorted_indices[::3]  # take every 3rd, starting from highest

        time = np.arange(ir_length) / fs
        offset = 2  # increased spacing

        legend_entries = []

        for idx, i in enumerate(selected_indices):
            ir = gammatone_irs[:, i]
            vertical_position = idx * offset
            (line,) = plt.plot(time, ir + vertical_position)
            legend_entries.append((f"CF: {center_freqs[i]:.0f} Hz", line))

        plt.xlabel("Time (s)")
        plt.title("Gammatone Impulse Responses (every 3rd, normalized per channel)")

        # Remove y-axis ticks and label
        plt.gca().set_yticks([])
        plt.ylabel("")

        # Reorder legend from top to bottom of the plot
        legend_entries = legend_entries[::-1]
        labels, handles = zip(*legend_entries)

        plt.legend(handles, labels, loc="upper right", fontsize="small")

        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save the plot
        plt.savefig(
            context_helper.get_base_file_path("gammatone_impulse_responses.png")
        )
        plt.close()

    def _plot_gammatone_output(
        self,
        gammatone_output: np.ndarray,
        time_axis: np.ndarray,
        center_freqs: np.ndarray,
        context_helper: "RunContextHelper",
    ) -> None:
        # Gammatonogram
        if self.output_path is None:
            return
        plt.figure(figsize=(10, 6))

        # Create meshgrid using channel indices for equal spacing
        num_channels = gammatone_output.shape[0]
        channel_axis = np.arange(num_channels)
        T, C = np.meshgrid(time_axis, channel_axis)

        pcm = plt.pcolormesh(
            T, C, np.abs(gammatone_output), shading="auto", cmap="viridis"
        )
        plt.xlabel("Time (s)")
        plt.ylabel("Channel Index")
        plt.title("Gammatone Filterbank Output")
        plt.colorbar(pcm, label="Amplitude")

        # Label a few channels with their corresponding center frequencies
        tick_locs = np.linspace(0, num_channels - 1, 8, dtype=int)
        tick_labels = [f"{center_freqs[i]:.0f} Hz" for i in tick_locs]
        plt.yticks(tick_locs, tick_labels)

        plt.tight_layout()
        out_path_gammatonogram = "gammatonogram_" + self.output_path
        plt.savefig(context_helper.get_base_file_path(out_path_gammatonogram))
        plt.close()

        plt.figure(figsize=(12, 8))
        # Example for one channel
        plt.subplot(2, 1, 1)

        cmap = plt.get_cmap("tab10")
        time_window = self.plot_time_window
        num_samples = int(time_window * context_helper.sampling_rate)

        for idx, ch in enumerate(self.plot_channels):
            plt.plot(
                time_axis[:num_samples],
                gammatone_output[ch, :num_samples],
                label=f"Ch {ch} (CF: {center_freqs[ch]:.1f} Hz)",
                color=cmap(idx % 10),
            )

        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title(f"Example Channels {self.plot_channels}")
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Frequency Response of filterbank
        plt.subplot(2, 1, 2)
        # Average RMS per channel
        freq_ticks = [100, 200, 500, 1000, 2000, 5000, 10000, 20000]
        freq_labels = [f"{tick} Hz" for tick in freq_ticks]
        rms_per_channel = np.sqrt(np.mean(gammatone_output**2, axis=1))
        plt.semilogx(center_freqs, rms_per_channel, "o-")
        plt.xlabel("Frequency (Hz)")
        plt.xticks(freq_ticks, freq_labels)
        plt.ylabel("RMS Amplitude")
        plt.title("Frequency response of gammatone-filterbank")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()

    def plot_center_frequency_table(
        self, center_freqs: np.ndarray, context_helper: "RunContextHelper"
    ) -> None:
        table_data = [[i, f"{cf:.1f}"] for i, cf in enumerate(center_freqs)]
        col_labels = ["Channel", "Center Frequency (Hz)"]

        fig, ax = plt.subplots(figsize=(4, len(center_freqs) * 0.3 + 1))
        ax.axis("off")

        table = ax.table(
            cellText=table_data,  # type: ignore
            colLabels=col_labels,
            cellLoc="center",
            loc="center",
        )

        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)

        plt.title("Center Frequencies per Channel")
        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path("center_frequency_table.png"))
        plt.close()
