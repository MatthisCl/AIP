from typing import Any, Literal, Optional
import numpy as np
from matplotlib import pyplot as plt
from auditory_model.src.modules.base import AuditoryModule
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class MultiHistogramPlotter(AuditoryModule):
    """
    Creates multiple PSTH (Peristimulus Time Histogram) plots from 3D input data.

    For 3D input (channels, trials, time_points):
    - First dimension represents channels
    - Second dimension represents trials
    - Third dimension represents time points
    - Creates horizontally stacked histogram plots for selected channels

    Uses sampling_rate from context_helper to convert time points to seconds
    """

    title: str
    x_label: str
    y_label: str
    bin_width_ms: float = 1.0  # Default bin width in milliseconds
    plot_channels: list[int] = []  # Which channels to plot

    file_name: Optional[str] = None
    """
    file name is the title by default. Overwrite if needed
    """

    module_name: Literal["MultiHistogramPlotter"] = "MultiHistogramPlotter"

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        """
        Process 3D spike data to create multiple PSTH plots
        Args:
            input: 3D numpy array containing spike data (channels x trials x time_points)
            context_helper: Contains sampling_rate and other context information
        """
        assert isinstance(input, np.ndarray), "Input must be a numpy array"

        if input.ndim != 3:
            raise ValueError(
                f"Input must be 3D array (channels x trials x time_points). Got shape: {input.shape}"
            )

        n_channels, n_trials, n_time_points = input.shape

        # Validate plot_channels
        if not self.plot_channels:
            # If no channels specified, plot all channels
            channels_to_plot = list(range(n_channels))
        else:
            # Validate that all requested channels exist
            for channel in self.plot_channels:
                if channel < 0 or channel >= n_channels:
                    raise ValueError(
                        f"Channel {channel} is out of range. Available channels: 0-{n_channels - 1}"
                    )
            channels_to_plot = self.plot_channels

        self._create_multi_psth(input, channels_to_plot, context_helper)
        return input

    def _create_multi_psth(
        self,
        input: np.ndarray,
        channels_to_plot: list[int],
        context_helper: "RunContextHelper",
    ) -> None:
        """Create multiple PSTH plots vertically stacked"""
        n_channels, n_trials, n_time_points = input.shape
        n_plots = len(channels_to_plot)

        # Convert time points to seconds
        time_points = np.arange(n_time_points) / context_helper.sampling_rate

        # Calculate bin edges in seconds
        bin_width_seconds = self.bin_width_ms / 1000.0
        max_time = time_points[-1]
        bin_edges = np.arange(0, max_time + bin_width_seconds, bin_width_seconds)

        # Pre-calculate all histograms to find global max for y-axis scaling
        all_counts = []

        for channel in channels_to_plot:
            # Get spike data for this channel
            channel_data = input[channel]  # Shape: (n_trials, n_time_points)

            # For each trial, find the spike times and collect them
            all_spike_times = []
            for trial in range(n_trials):
                spike_indices = np.where(channel_data[trial] == 1)[0]
                spike_times = spike_indices / context_helper.sampling_rate
                all_spike_times.extend(spike_times)

            # Create histogram
            counts, _ = np.histogram(all_spike_times, bins=bin_edges)
            all_counts.append(counts)

        # Find global maximum for consistent y-axis scaling
        global_max = max(max(counts) for counts in all_counts) if all_counts else 0

        # Create figure with vertically stacked subplots
        fig, axes = plt.subplots(n_plots, 1, figsize=(10, 4 * n_plots))
        if n_plots == 1:
            axes = [axes]  # Make it a list for consistent indexing

        # Plot each channel with consistent y-axis limits
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        for i, (channel, counts) in enumerate(zip(channels_to_plot, all_counts)):
            # Plot histogram as bars
            axes[i].bar(
                bin_centers,
                counts,
                width=bin_width_seconds * 0.8,
                alpha=0.7,
                edgecolor="black",
            )

            # Set consistent y-axis limits
            axes[i].set_ylim(0, global_max * 1.05)  # Add 5% padding at top

            axes[i].set_title(f"Channel {channel} (n: {n_trials})")
            axes[i].set_xlabel(self.x_label)
            axes[i].set_ylabel(self.y_label)
            axes[i].grid(True, alpha=0.3)

        # Set overall title
        fig.suptitle(self.title, fontsize=16)
        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.file_name or self.title))
        plt.close()

    @classmethod
    def multi_psth(
        cls, plot_channels: list[int] = [], bin_width_ms: float = 50.0
    ) -> "MultiHistogramPlotter":
        return MultiHistogramPlotter(
            title="Multi-Channel Peristimulus Time Histogram",
            x_label="Time [s]",
            y_label="Spike Count",
            bin_width_ms=bin_width_ms,
            plot_channels=plot_channels,
        )
