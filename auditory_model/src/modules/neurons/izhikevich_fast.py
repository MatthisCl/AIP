from typing import Any, Literal, Optional
import numpy as np

from auditory_model.src.modules.base import AuditoryModule
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper

MAX_PEAK_VOLTAGE = 30


class MultiChannelFastIzhikevichModel(AuditoryModule):
    module_name: Literal["MultiChannelIzhikevichModelFast"] = (
        "MultiChannelIzhikevichModelFast"
    )
    """
    Model described in https://www.izhikevich.org/publications/spikes.pdf
    
    Model is adapted to handles both single and multi-channel inputs uniformly.
    Now with vectorized computation for improved performance.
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

    initial_random_neuron_current_lower_bound: float = -75.0
    initial_random_neuron_current_upper_bound: float = -45.0
    n_samples: int = 1
    """
    Number of independent runs of the simulation. 
    If n_samples=1, output shape is (n_channels, n_time_steps).
    If n_samples>1, output shape is (n_samples, n_channels, n_time_steps).
    """

    def _simulate_neurons_vectorized(
        self, I_currents: np.ndarray, dt: float, time: np.ndarray
    ) -> tuple:
        """
        Simulate Izhikevich neurons using vectorized operations with individual noise per sample.

        Args:
            I_currents (np.ndarray): Input currents with shape (n_samples, n_channels, n_time_steps)
            dt (float): Time step in ms
            time (np.ndarray): Time array

        Returns:
            tuple: (membrane_potentials, spike_times_list)
                - membrane_potentials: Shape (n_samples, n_channels, n_time_steps)
                - spike_times_list: List of lists with structure [sample][channel] = [spike_times]
        """
        n_samples, n_channels, n_time_steps = I_currents.shape

        # Generate unique noise for each sample - shape (n_samples, n_channels, n_time_steps)
        noise = np.random.normal(
            loc=self.noise_mean,
            scale=self.noise_std,
            size=(n_samples, n_channels, n_time_steps),
        )
        I_currents_noisy = I_currents + noise

        # Reshape to (n_samples * n_channels, n_time_steps) for vectorized processing
        I_currents_reshaped = I_currents_noisy.reshape(
            n_samples * n_channels, n_time_steps
        )
        total_neurons = n_samples * n_channels

        # Initialize variables for all neurons
        v = np.full((total_neurons, n_time_steps), self.c, dtype=np.float64)
        u = np.zeros((total_neurons, n_time_steps), dtype=np.float64)

        # Random initial conditions for each neuron
        v[:, 0] = np.random.uniform(
            self.initial_random_neuron_current_lower_bound,
            self.initial_random_neuron_current_upper_bound,
            size=total_neurons,
        )
        u[:, 0] = self.b * v[:, 0]

        # Track spikes for each neuron
        spike_times = [[] for _ in range(total_neurons)]

        # Vectorized simulation loop - ONLY loop over time
        for i in range(1, n_time_steps):
            # Find neurons that spiked in previous time step
            spiked = v[:, i - 1] >= MAX_PEAK_VOLTAGE

            # Handle spiked neurons
            if np.any(spiked):
                v[spiked, i - 1] = MAX_PEAK_VOLTAGE
                v[spiked, i] = self.c
                u[spiked, i] = u[spiked, i - 1] + self.d

                # Record spike times
                spiked_neurons = np.where(spiked)[0]
                for neuron_idx in spiked_neurons:
                    spike_times[neuron_idx].append(time[i - 1])

            # Update non-spiked neurons using vectorized Izhikevich equations
            non_spiked = ~spiked
            if np.any(non_spiked):
                v_prev = v[non_spiked, i - 1]
                u_prev = u[non_spiked, i - 1]
                I_prev = I_currents_reshaped[non_spiked, i - 1]

                # Izhikevich equations (vectorized)
                dv = (0.04 * v_prev**2 + 5 * v_prev + 140 - u_prev + I_prev) * dt
                du = (self.a * (self.b * v_prev - u_prev)) * dt

                v[non_spiked, i] = v_prev + dv
                u[non_spiked, i] = u_prev + du

        # Reshape outputs back to original structure
        v = v.reshape(n_samples, n_channels, n_time_steps)

        # Restructure spike_times to match (n_samples, n_channels)
        spike_times_structured = []
        for sample_idx in range(n_samples):
            sample_spikes = []
            for ch_idx in range(n_channels):
                neuron_idx = sample_idx * n_channels + ch_idx
                sample_spikes.append(spike_times[neuron_idx])
            spike_times_structured.append(sample_spikes)

        return v, spike_times_structured

    def _process_channels(
        self, input_currents: np.ndarray, context_helper: "RunContextHelper"
    ) -> np.ndarray:
        """Process channels using vectorized computation."""
        n_channels, n_time_steps = input_currents.shape

        # ms per step
        dt = (1 / context_helper.sampling_rate) * 1000
        # Time in ms
        time = np.arange(0, n_time_steps * dt, dt)

        # Expand input to (n_samples, n_channels, n_time_steps)
        input_currents = np.broadcast_to(
            input_currents[np.newaxis, :, :], (self.n_samples, n_channels, n_time_steps)
        )

        # Simulate all neurons simultaneously with noise applied inside
        all_membrane_potentials, all_spike_times = self._simulate_neurons_vectorized(
            input_currents, dt, time
        )

        return all_membrane_potentials

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        """
        Process input through Izhikevich neuron model.

        Args:
            input: Either numpy array (1D or 2D)
            context_helper: Context with sampling rate and file path info

        Returns:
            Membrane potentials array:
            - If n_samples=1: (n_channels, n_time_steps)
            - If n_samples>1: (n_samples, n_channels, n_time_steps)
        """

        if isinstance(input, np.ndarray):
            # Ensure input is 2D: (n_channels, n_time_steps)
            if input.ndim == 1:
                input = input.reshape(1, -1)
            elif input.ndim == 2:
                pass
            else:
                raise ValueError(f"Input must be 1D or 2D array, got {input.ndim}D")

            result = self._process_channels(input, context_helper)

            # Extract single element if n_samples=1
            if self.n_samples == 1:
                result = result[0]

            return result
        else:
            raise ValueError(f"Invalid input: {input}")
