from typing import Any, Literal, Optional, List
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.utils.helpers import center_frequencies_glasberg
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper

MAX_PEAK_VOLTAGE = 30


class IzhikevichModel(AuditoryModule):
    module_name: Literal["IzhikevichModel"] = "IzhikevichModel"
    """
    Model described in https://www.izhikevich.org/publications/spikes.pdf
    """

    a: float = 0.02
    """The parameter a describes the time scale of the recovery variable u. Smaller values result in slower recovery. A typical value is a = 0:02"""
    b: float = 0.2
    """
    The parameter b describes the sensitivity of the recovery variable
    u to the subthreshold fluctuations of the membrane potential v.
    Greater values couple v and u more strongly resulting in possible
    subthreshold oscillations and low-threshold spiking dynamics. A
    typical value is b = 0:2. The case b < a(b > a) corresponds
    to saddle-node (Andronov-Hopf) bifurcation of the resting state
    """
    c: float = -65
    """
    The parameter c describes the after-spike reset value of the mem-
    brane potential v caused by the fast high-threshold K+ conduc-
    tances. A typical value is c = 65 mV
    """
    d: float = 2
    """
    The parameter d describes after-spike reset of the recovery vari-
    able u caused by slow high-threshold Na+ and K+ conductances.
    A typical value is d = 2.
    """

    constant_input_current: Optional[float] = 0.0
    """
    Ignored when numpy array is provided as input.
    """

    noise_mean: float = 5.0
    noise_std: float = 8.0
    """
    Using Gaussian noise allows the model to simulate both excitatory and inhibitory fluctuations in the input current.
    Set high enough to lead to some spontaneous activity.
    """

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        # Izhikevich neuron parameters for "regular spiking"

        # Simulation parameters

        if isinstance(input, np.ndarray):
            I_current = input
            # ms per step
            dt = (1 / context_helper.sampling_rate) * 1000
            # Time in ms
            time = np.arange(0, len(I_current) * dt, dt)
        else:
            T = 1000  # ms
            dt = (1 / context_helper.sampling_rate) * 1000  # time step in ms
            time = np.arange(0, T, dt)
            assert self.constant_input_current is not None, (
                "If no numpy array is supplied you set a constant voltage"
            )
            I_current = self.constant_input_current * np.ones_like(time)

        noise = np.random.normal(self.noise_mean, self.noise_std, size=time.shape)
        I_current += noise

        # Initialize variables
        v = self.c * np.ones_like(time)  # Membrane potential
        u = self.b * v  # Recovery variable

        # To store spikes
        spike_times = []

        # Simulation loop
        for i in range(1, len(time)):
            if v[i - 1] >= MAX_PEAK_VOLTAGE:
                v[i - 1] = MAX_PEAK_VOLTAGE  # spike
                v[i] = self.c
                u[i] = u[i - 1] + self.d
                spike_times.append(time[i - 1])
            else:
                # Hard coded values from the paper
                dv = (
                    0.04 * v[i - 1] ** 2
                    + 5 * v[i - 1]
                    + 140
                    - u[i - 1]
                    + I_current[i - 1]
                ) * dt
                du = (self.a * (self.b * v[i - 1] - u[i - 1])) * dt
                v[i] = v[i - 1] + dv
                u[i] = u[i - 1] + du

        # Plotting
        plt.figure(figsize=(10, 5))
        plt.plot(time, v, label="Membrane potential (v)")
        plt.title("Izhikevich Neuron Model - Regular Spiking")
        plt.xlabel("Time (ms)")
        plt.ylabel("Membrane Potential (mV)")
        plt.grid(True)
        plt.legend()
        plt.savefig(context_helper.get_base_file_path("neuron.png"))
        plt.close()

        return v


class MultiChannelIzhikevichModel(AuditoryModule):
    module_name: Literal["MultiChannelIzhikevichModel"] = "MultiChannelIzhikevichModel"
    """
    Model described in https://www.izhikevich.org/publications/spikes.pdf
    
    Model is adapted to handles both single and multi-channel inputs uniformly.
    """

    a: float = 0.02
    """The parameter a describes the time scale of the recovery variable u. Smaller values result in slower recovery. A typical value is a = 0.02"""
    b: float = 0.2
    """
    The parameter b describes the sensitivity of the recovery variable
    u to the subthreshold fluctuations of the membrane potential v.
    Greater values couple v and u more strongly resulting in possible
    subthreshold oscillations and low-threshold spiking dynamics. A
    typical value is b = 0.2. If b < a, the system undergoes a saddle-node
    bifurcation; if b > a, it undergoes an Andronov-Hopf bifurcation.
    """
    c: float = -65
    """
    The parameter c describes the after-spike reset value of the mem-
    brane potential v caused by the fast high-threshold K+ conduc-
    tances. A typical value is c = 65 mV
    """
    d: float = 2
    """
    The parameter d describes after-spike reset of the recovery vari-
    able u caused by slow high-threshold Na+ and K+ conductances.
    A typical value is d = 2.
    """

    constant_input_current: Optional[float] = 0.0
    """
    Ignored when numpy array is provided as input.
    """

    noise_mean: float = 5.0
    noise_std: float = 8.0
    """
    Using Gaussian noise allows the model to simulate both excitatory and inhibitory fluctuations in the input current.
    Set high enough to lead to some spontaneous activity.
    """

    plot_channels: Optional[List[int]] = [2, 8, 9, 24]
    """
    List of channel indices to plot. If None, plots first 5 channels.
    """

    initial_random_neuron_current_lower_bound: float = -75.0
    initial_random_neuron_current_upper_bound: float = -45.0

    save_plots: bool = True

    def add_noise_to_channel(
        self,
        input_current: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        """
        Adds Gaussian noise to a single channel input current.

        Args:
            input_current (np.ndarray): 1D array of current for one channel.
            n_samples (int): Number of time samples.

        Returns:
            np.ndarray: Noisy current for the channel.
        """
        noise = np.random.normal(
            loc=self.noise_mean, scale=self.noise_std, size=n_samples
        )
        return input_current + noise

    def _simulate_neuron(
        self,
        I_current: np.ndarray,
        dt: float,
        time: np.ndarray,
        PADDING: int = 0,
        padded_time_offset: float = 0.0,
    ) -> tuple:
        """
        Simulate single Izhikevich neuron.

        Returns:
            tuple: (membrane_potentials, spike_times)
        """
        # Initialize variables
        v = self.c * np.ones_like(time)  # Membrane potential
        u = self.b * v
        v[0] = np.random.uniform(
            self.initial_random_neuron_current_lower_bound,
            self.initial_random_neuron_current_upper_bound,
            size=1,
        )
        # Recovery variable
        spike_times = []

        # Simulation loop
        for i in range(1, len(time)):
            if v[i - 1] >= MAX_PEAK_VOLTAGE:
                v[i - 1] = MAX_PEAK_VOLTAGE  # spike
                v[i] = self.c
                u[i] = u[i - 1] + self.d
                # Only record spike times after the padding silumation
                if i > PADDING:
                    # We dont need to subtract the padding time offset here because we are using the actual time array (0 padded)
                    spike_times.append(time[i - 1])
            else:
                # Izhikevich equations with
                # hard coded values from the paper
                dv = (
                    0.04 * v[i - 1] ** 2
                    + 5 * v[i - 1]
                    + 140
                    - u[i - 1]
                    + I_current[i - 1]
                ) * dt
                du = (self.a * (self.b * v[i - 1] - u[i - 1])) * dt
                v[i] = v[i - 1] + dv
                u[i] = u[i - 1] + du

        return v, spike_times

    def _process_channels(
        self, input_currents: np.ndarray, context_helper: "RunContextHelper"
    ) -> np.ndarray:
        """Process all channels uniformly."""
        n_channels, n_samples = input_currents.shape
        # ms per step

        PADDING = 10000
        dt = (1 / context_helper.sampling_rate) * 1000
        # Time in ms
        time = np.linspace(0, (n_samples - 1) * dt, n_samples)
        assert len(time) == n_samples, (
            f"Time length is not correct: {len(time)} != {n_samples}"
        )
        n_samples_without_padding = len(time)
        time_with_padding = np.pad(time, (PADDING, 0))
        n_samples_with_padding = len(time_with_padding)
        assert n_samples_with_padding == n_samples_without_padding + PADDING, (
            f"Padding is not correct: {n_samples_with_padding} != {n_samples_without_padding} + {PADDING}"
        )
        padded_time_offset = PADDING * dt

        context_helper.log(
            f"Processing {n_channels} channel(s) with Izhikevich model..."
        )

        # Initialize output arrays using actual time array length
        all_membrane_potentials = np.zeros((n_channels, n_samples_without_padding))
        all_spike_times = []
        spike_counts = np.zeros(n_channels)

        # Process each channel identically
        for ch in range(n_channels):
            I_current = np.pad(input_currents[ch, :], (PADDING, 0))

            # Add noise - use actual padded length
            I_current_noisy = self.add_noise_to_channel(
                I_current, n_samples_with_padding
            )

            # Simulate neuron
            v_padded, spike_times = self._simulate_neuron(
                I_current_noisy, dt, time_with_padding, PADDING, padded_time_offset
            )

            # Use actual array lengths for slicing
            all_membrane_potentials[ch, :] = v_padded[
                PADDING : PADDING + n_samples_without_padding
            ]
            all_spike_times.append(spike_times)
            spike_counts[ch] = len(spike_times)

            if n_channels > 10 and ch % 10 == 0:  # Progress update for many channels
                context_helper.log(f"Processed {ch + 1}/{n_channels} channels")

        context_helper.log(
            f"Izhikevich processing completed: {all_membrane_potentials.shape}"
        )
        context_helper.log(
            f"Total spikes across all channels: {int(np.sum(spike_counts))}"
        )

        # Create appropriate visualization
        self._plot_results(
            all_membrane_potentials, all_spike_times, time, context_helper
        )

        return all_membrane_potentials

    def _process_constant_current(self, context_helper: "RunContextHelper") -> dict:
        """Process with constant current (legacy behavior)."""
        T = 1  # s
        dt = 1 / context_helper.sampling_rate  # time step in ms
        time = np.arange(0, T, dt)

        assert self.constant_input_current is not None, (
            "If no numpy array is supplied you must set a constant voltage"
        )

        I_current = self.constant_input_current * np.ones_like(time)

        # Add noise
        I_current = self.add_noise_to_channel(I_current, n_samples=time.shape[0])

        # Simulate neuron
        v, spike_times = self._simulate_neuron(I_current, dt, time)

        # Return in same format as multi-channel
        return v.reshape(1, -1)

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        """
        Process input through Izhikevich neuron model.

        Args:
            input: Either numpy array (1D or 2D) or constant current value
            context_helper: Context with sampling rate and file path info

        Returns:
            Dictionary containing results for all channels
        """

        if isinstance(input, np.ndarray):
            # Ensure input is 2D: (n_channels, n_samples)
            if input.ndim == 1:
                # Reshape to (1, n_samples)
                input = input.reshape(1, -1)
            elif input.ndim == 2:
                pass
            else:
                raise ValueError(f"Input must be 1D or 2D array, got {input.ndim}D")

            # Process all channels uniformly
            context_helper.log(
                f"Start processing with {input.shape[0]} input channels."
            )
            return self._process_channels(input, context_helper)
        else:
            # Constant current simulation
            context_helper.log("Start processing with constant current.")
            return self._process_constant_current(context_helper)

    def _plot_results(
        self,
        membrane_potentials: np.ndarray,
        spike_times: List[List[float]],
        time: np.ndarray,
        context_helper: "RunContextHelper",
    ):
        """Create appropriate visualization based on number of channels."""
        n_channels = membrane_potentials.shape[0]

        if self.save_plots:
            if n_channels == 1:
                # Single channel plot (legacy style)
                self._plot_single_channel(membrane_potentials[0], time, context_helper)
            else:
                # Multi-channel plots
                self._plot_multi_channel(
                    membrane_potentials, spike_times, time, context_helper
                )
                self._plot_spike_statistics(spike_times, context_helper)

    def _plot_single_channel(
        self, v: np.ndarray, time: np.ndarray, context_helper: "RunContextHelper"
    ):
        """Plot results for single channel."""
        plt.figure(figsize=(10, 5))
        plt.plot(time, v, label="Membrane potential (v)")
        plt.title("Izhikevich Neuron Model - Regular Spiking")
        plt.xlabel("Time (ms)")
        plt.ylabel("Membrane Potential (mV)")
        plt.grid(True)
        plt.legend()
        plt.savefig(context_helper.get_base_file_path("izhikevich_single.png"))
        plt.close()

    def _plot_multi_channel(
        self,
        membrane_potentials: np.ndarray,
        spike_times: List[List[float]],
        time: np.ndarray,
        context_helper: "RunContextHelper",
    ):
        """Create visualization for multi-channel results."""
        n_channels = membrane_potentials.shape[0]

        # Determine which channels to plot
        if self.plot_channels is None:
            channels_to_plot = list(range(min(5, n_channels)))  # First 5 channels
        else:
            channels_to_plot = [ch for ch in self.plot_channels if ch < n_channels]

        # Create subplot figure
        fig, axes = plt.subplots(
            len(channels_to_plot) + 1, 1, figsize=(12, 2 * len(channels_to_plot) + 3)
        )
        if len(channels_to_plot) == 1:
            axes = [axes]  # Make it iterable

        center_freqs = center_frequencies_glasberg(
            context_helper.f_max, context_helper.f_min, context_helper.num_channels
        )
        # Plot individual channels
        for idx, ch in enumerate(channels_to_plot):
            ax = axes[idx] if len(channels_to_plot) > 1 else axes[0]
            ax.plot(time, membrane_potentials[ch, :], "b-", linewidth=0.8)
            ax.set_ylabel(f"Channel {ch}\nPotential (mV)")
            ax.grid(True, alpha=0.3)
            ax.set_title(
                f"Channel {ch} ({int(center_freqs[ch])} Hz): {len(spike_times[ch])} spikes"
            )

        # Plot spike raster for all channels
        raster_ax = axes[-1] if len(axes) > 1 else plt.gca()
        for ch in range(min(n_channels, 50)):  # Limit to 50 channels for visibility
            if spike_times[ch]:
                raster_ax.scatter(
                    spike_times[ch],
                    [ch] * len(spike_times[ch]),
                    s=1,
                    c="red",
                    alpha=0.7,
                )

        raster_ax.set_xlabel("Time (ms)")
        raster_ax.set_ylabel("Channel")
        raster_ax.set_title(f"Spike Raster Plot (first {min(n_channels, 50)} channels)")
        raster_ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            context_helper.get_base_file_path("izhikevich_multi_channel.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    def _plot_spike_statistics(
        self, spike_times: List[List[float]], context_helper: "RunContextHelper"
    ):
        """Plot spike count statistics across channels."""
        spike_counts = [len(spikes) for spikes in spike_times]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
        gs = gridspec.GridSpec(1, 3, width_ratios=[1, 0.2, 1])
        # Spike counts per channel
        channels = np.arange(len(spike_counts))
        ax1.bar(channels, spike_counts, alpha=0.7)
        ax1.set_xlabel("Channel")
        ax1.set_ylabel("Spike Count")
        ax1.set_title("Spike Counts per Channel")
        ax1.grid(True, alpha=0.3)

        fig.add_subplot(gs[1]).axis("off")

        # Histogram of spike counts
        ax2.hist(spike_counts, bins=50, alpha=0.7, edgecolor="black")
        ax2.set_xlabel("Number of Spikes per Channel")
        ax2.set_ylabel("Number of Channels")
        ax2.set_title("Distribution of Spiking Activity Across Channels")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            context_helper.get_base_file_path("izhikevich_statistics.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
