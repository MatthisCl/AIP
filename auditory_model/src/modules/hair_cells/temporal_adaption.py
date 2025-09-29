from typing import Literal, TYPE_CHECKING
import numpy as np
import matplotlib.pyplot as plt

from auditory_model.src.modules.base import AuditoryModule

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class TemporalAdaptionModule(AuditoryModule):
    """
    Simulates short-term temporal adaptation observed in the inner hair cells (IHCs) and their synapses.
    In the auditory system, inner hair cells transduce mechanical vibrations into neural signals,
    which are then transmitted to auditory nerve fibers via synapses.
    - Fast adaptation describes how ion channels 'switch off' quickly after a stimulus,
    resulting in a weaker response if the signal persists.
    - Slow adaptation reflects the gradual depletion and replenishment of messenger substances
    (vesicles) at the synapse, resulting in a decrease in signal transmission over a longer period.
    """

    plot_channel: int = 7
    output_path: str

    # Test values for modeling inner hair cell behaviour
    TAU_FAST: float = 2e-3  # 0.5 ms, fast ion channel inactivation
    TAU_SLOW: float = 60e-3  # 10 ms, synaptic vesicle replenishment
    ADAPTATION_STRENGTH: float = 0.3  # Higher is stronger adaption

    module_name: Literal["temporal_adaption_ihc"] = "temporal_adaption_ihc"

    def _apply_adaptation(self, signal: np.ndarray, fs: int) -> np.ndarray:
        """
        Apply temporal adaptation to signal signal.

        Parameters:
            signal: Rectified input signal (n_channels, size)
            alpha_fast: Fast adaptation decay factor
            alpha_slow: Slow adaptation decay factor

        Returns:
            Adapted signal (n_channels, size)
        """
        dt = 1.0 / fs  # Time step duration

        # Compute decay factors for fast and slow adaptation based on time constants
        # Exponential decay models how the cell's response fades gradually over time,
        # reflecting continuous, leaky integration of past stimuli rather than sudden steps.
        alpha_fast = np.exp(-dt / self.TAU_FAST)
        alpha_slow = np.exp(-dt / self.TAU_SLOW)

        n_channels, size = signal.shape

        # Initialize adaptation states (start with no adaptation)
        adapt_fast = np.zeros(n_channels)
        adapt_slow = np.zeros(n_channels)

        vsol = np.zeros((n_channels, size))  # Output adapted signal

        for i in range(size):
            # Update fast adaptation: recent inputs contribute more, older inputs decay exponentially
            adapt_fast = alpha_fast * adapt_fast + (1 - alpha_fast) * signal[:, i]

            # Update slow adaptation: integrates input over longer timescale similarly
            adapt_slow = alpha_slow * adapt_slow + (1 - alpha_slow) * signal[:, i]

            # Subtract combined adaptation from input to simulate reduced neural response over time
            adapted = signal[:, i] - self.ADAPTATION_STRENGTH * (
                adapt_fast + adapt_slow
            )

            # Clip negative values to zero: firing rates or synaptic release can't be negative
            adapted = np.maximum(adapted, 0)

            vsol[:, i] = adapted

        return vsol

    def _plot_adaption(
        self,
        signal: np.ndarray,
        channel,
        context_helper: "RunContextHelper",
    ):
        time_axis = np.arange(signal.shape[1]) / context_helper.sampling_rate

        plt.figure(figsize=(12, 5))
        plt.plot(
            time_axis[:],
            signal[channel, :],
            label="Temporal adapted signal",
            linewidth=2,
        )
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title("Temporal adapted Signal")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()

    def process(
        self, input: np.ndarray, context_helper: "RunContextHelper"
    ) -> np.ndarray:
        adaption = self._apply_adaptation(input, context_helper.sampling_rate)

        if context_helper.should_save_plots():
            self._plot_adaption(adaption, self.plot_channel, context_helper)

        return adaption
