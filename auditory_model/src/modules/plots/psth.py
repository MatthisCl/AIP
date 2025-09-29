from typing import Any, Literal, Optional
import numpy as np
from matplotlib import pyplot as plt
from auditory_model.src.modules.base import AuditoryModule
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class HistogramPlotter(AuditoryModule):
    """
    Creates a PSTH (Peristimulus Time Histogram) from spike data.

    For 2D input (samples, time_points):
    - First dimension represents samples/trials
    - Second dimension represents time points
    - Creates histogram of spike times across all trials

    For 1D input (time_points):
    - Single trial of spike data
    - Creates histogram of spike times

    Uses sampling_rate from context_helper to convert time points to seconds
    """

    title: str
    x_label: str
    y_label: str
    bin_width_ms: float = 1.0  # Default bin width in milliseconds

    file_name: Optional[str] = None
    """
    file name is the title by default. Overwrite if needed
    """

    module_name: Literal["HistogramPlotter"] = "HistogramPlotter"

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        """
        Process spike data to create PSTH
        Args:
            input: 1D or 2D numpy array containing spike data (binary: 0 or 1)
            context_helper: Contains sampling_rate and other context information
        """
        assert isinstance(input, np.ndarray), "Input must be a numpy array"

        if input.ndim == 2:
            self._create_2d_psth(input, context_helper)
        elif input.ndim == 1:
            self._create_1d_psth(input, context_helper)
        else:
            raise ValueError(
                f"Not compatible np input dim (must be 1 or 2). Got shape: {input.shape}"
            )

        return input

    def _create_2d_psth(
        self, input: np.ndarray, context_helper: "RunContextHelper"
    ) -> None:
        """Create PSTH from 2D spike data (trials x time_points)"""
        n_trials, n_time_points = input.shape

        # Convert time points to seconds
        time_points = np.arange(n_time_points) / context_helper.sampling_rate

        # Calculate bin edges in seconds
        bin_width_seconds = self.bin_width_ms / 1000.0
        max_time = time_points[-1]
        bin_edges = np.arange(0, max_time + bin_width_seconds, bin_width_seconds)

        # For each trial, find the spike times and collect them
        all_spike_times = []
        for trial in range(n_trials):
            spike_indices = np.where(input[trial] == 1)[0]
            spike_times = spike_indices / context_helper.sampling_rate
            all_spike_times.extend(spike_times)

        # Create histogram
        plt.figure(figsize=(10, 4))
        counts, _ = np.histogram(all_spike_times, bins=bin_edges)

        # Plot histogram as bars
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        plt.bar(
            bin_centers,
            counts,
            width=bin_width_seconds * 0.8,
            alpha=0.7,
            edgecolor="black",
        )

        plt.title(self.title + f" (n: {n_trials})")
        plt.xlabel(self.x_label)
        plt.ylabel(self.y_label)
        plt.grid(True, alpha=0.3)
        plt.savefig(context_helper.get_base_file_path(self.file_name or self.title))
        plt.close()

    def _create_1d_psth(
        self, input: np.ndarray, context_helper: "RunContextHelper"
    ) -> None:
        """Create PSTH from 1D spike data (single trial)"""
        n_time_points = input.shape[0]

        # Convert time points to seconds
        time_points = np.arange(n_time_points) / context_helper.sampling_rate

        # Calculate bin edges in seconds
        bin_width_seconds = self.bin_width_ms / 1000.0
        max_time = time_points[-1]
        bin_edges = np.arange(0, max_time + bin_width_seconds, bin_width_seconds)

        # Find spike times
        spike_indices = np.where(input == 1)[0]
        spike_times = spike_indices / context_helper.sampling_rate

        # Create histogram
        plt.figure(figsize=(10, 4))
        counts, _ = np.histogram(spike_times, bins=bin_edges)

        # Plot histogram as bars
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        plt.bar(
            bin_centers,
            counts,
            width=bin_width_seconds * 0.8,
            alpha=0.7,
            edgecolor="black",
        )

        plt.title(self.title + " (n: 1)")
        plt.xlabel(self.x_label)
        plt.ylabel(self.y_label)
        plt.grid(True, alpha=0.3)
        plt.savefig(context_helper.get_base_file_path(self.file_name or self.title))
        plt.close()

    @classmethod
    def psth(cls, bin_width_ms: float = 50.0) -> "HistogramPlotter":
        return HistogramPlotter(
            title="Peristimulus Time Histogram",
            x_label="Time [s]",
            y_label="Spike Count",
            bin_width_ms=bin_width_ms,
        )
