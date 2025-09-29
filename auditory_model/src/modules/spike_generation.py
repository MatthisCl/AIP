import numpy as np
import matplotlib.pyplot as plt
from typing import Any, Literal

from auditory_model.src.modules.base import AuditoryModule

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class SpikeGenerationModule(AuditoryModule):
    threshold: float = 0.1
    refractory_ms: float = 2.0
    output_path: str

    module_name: Literal["spike_generation"] = "spike_generation"

    def process(self, input: Any, context_helper: "RunContextHelper"):
        """
        Input: power_output from filterbank (shape: [channels, time])
        Output: spike matrix (binary: [channels, time])
        """
        sr = context_helper.sampling_rate
        assert isinstance(input, np.ndarray), "Input must be a NumPy array"
        power = input

        # Step 1: Normalize power (approximating IHC potential)
        norm_power = power / (np.max(power) + 1e-12)

        # Step 2: Poisson spike generation per channel
        num_channels, num_samples = norm_power.shape
        spikes = np.zeros_like(norm_power, dtype=np.uint8)

        refractory_samples = int((self.refractory_ms / 1000.0) * sr)
        last_spike_idx = np.full((num_channels,), -refractory_samples)

        for t in range(num_samples):
            for ch in range(num_channels):
                if t - last_spike_idx[ch] < refractory_samples:
                    continue  # still in refractory period

                # Probability of spike based on signal strength
                p_spike = norm_power[ch, t]
                if np.random.rand() < p_spike:
                    spikes[ch, t] = 1
                    last_spike_idx[ch] = t

        # Optional: plot a raster
        plt.figure(figsize=(10, 6))
        for ch in range(num_channels):
            spike_times = np.where(spikes[ch] == 1)[0] / sr
            plt.vlines(spike_times, ch + 0.5, ch + 1.5)
        plt.xlabel("Time (s)")
        plt.ylabel("Channel (Frequency Band)")
        plt.title("Spike Raster Plot")
        plt.ylim(0.5, num_channels + 0.5)
        plt.tight_layout()

        plt.savefig(context_helper.get_base_file_path(self.output_path))
        print(f"Spike raster plot saved to {self.output_path}")

        return spikes


class LeakyIntegrateAndFireNeuronModule(AuditoryModule):
    threshold: float = 0.1  # Spike threshold
    refractory_ms: float = 2.0  # Refractory period (ms)
    tau_ms: float = 10.0  # Membrane time constant (ms)
    output_path: str
    V_rest: float = 0.0  # Resting potential
    V_reset: float = 0.0  # Reset potential after spike

    module_name: Literal["lif_neuron"] = "lif_neuron"

    def process(self, input: Any, context_helper: "RunContextHelper"):
        sr = context_helper.sampling_rate
        assert isinstance(input, np.ndarray), "Input must be a NumPy array"
        power = input
        num_channels, num_samples = power.shape
        dt = 1.0 / sr
        tau = self.tau_ms / 1000.0
        refractory_samples = int((self.refractory_ms / 1000.0) * sr)

        # Normalize per channel for fair comparison
        norm_power = power / (np.max(power, axis=1, keepdims=True) + 1e-12)

        spikes = np.zeros_like(norm_power, dtype=np.uint8)
        V = np.full(num_channels, self.V_rest, dtype=np.float32)  # Membrane potential
        last_spike_idx = np.full((num_channels,), -refractory_samples)

        for t in range(num_samples):
            for ch in range(num_channels):
                # Handle refractory period
                if t - last_spike_idx[ch] < refractory_samples:
                    continue  # Neuron is refractory, skip update

                # LIF membrane update: dV/dt = (-V + input) / tau
                dV = dt / tau * (-V[ch] + norm_power[ch, t])
                V[ch] += dV

                # Check for spike
                if V[ch] >= self.threshold:
                    spikes[ch, t] = 1
                    V[ch] = self.V_reset  # Reset after spike
                    last_spike_idx[ch] = t

        # Plot raster
        plt.figure(figsize=(10, 6))
        for ch in range(num_channels):
            spike_times = np.where(spikes[ch] == 1)[0] / sr
            plt.vlines(spike_times, ch + 0.5, ch + 1.5)
        plt.xlabel("Time (s)")
        plt.ylabel("Channel (Frequency Band)")
        plt.title("LIF Neuron Spike Raster Plot")
        plt.ylim(0.5, num_channels + 0.5)
        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        print(f"LIF spike raster plot saved to {self.output_path}")
        return spikes
