from typing import Literal, TYPE_CHECKING
import numpy as np
import matplotlib.pyplot as plt

from auditory_model.src.modules.base import AuditoryModule

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper

RectificationMode = Literal["log", "tanh", "max"]


class RectificationModule(AuditoryModule):
    """
    Simulates the rectification of cochlear vibrations.

    Processes input signals representing cochlear vibrations,
    where ion channels are modeled to open preferentially to one phase
    of the signal. See Auditory Neuroscience: Making Sense of Sound Figure 2.8.
    Supports different rectification modes: tanh, log, and max.
    See /documentation/Rectification_Functions.png for different modes.
    """

    mode: RectificationMode = "log"
    sharpness: float = 5.0
    plot_channel: int = 7
    plot_time_window: float = 0.004

    module_name: Literal["rectification"] = "rectification"
    output_path: str

    def ihc_rectifier(
        self,
        signal: np.ndarray,
        mode: str = "tanh",
        sharpness: float = 5.0,
    ) -> np.ndarray:
        """
        Apply a biologically-inspired soft half-wave rectification to the input signal.

        Parameters:
            signal : The input signal array (e.g., output from basilar membrane for a single channel).
            mode : The rectification mode to use.
                Options:
                    - "tanh": Smooth rectification using a scaled tanh.
                    - "log": Smooth approximation using softplus (log(1 + exp(beta * x)) / beta).
                    - "max": Simple max(x, 0) rectification.
            sharpness : float, optional
                Controls the steepness of the transition. Higher = closer to hard rectifier.
        """
        print(f"Using rectification mode: {mode}")
        if mode == "tanh":
            s = (1.0 / np.max(signal)) * sharpness
            # tanh-based soft half-wave rectifier
            return signal * (0.5 + 0.5 * np.tanh(s * signal))
        elif mode == "log":
            s = (1.0 / np.max(signal)) * sharpness
            # Numerically stable softplus approximation
            return np.log1p(np.exp(s * signal)) / s
        elif mode == "max":
            return np.maximum(0, signal)
        else:
            raise ValueError(
                f"Unsupported rectification mode: '{mode}'. Use 'tanh' or 'log'."
            )

    def _plot_rectified(
        self,
        rectified: np.ndarray,
        channel,
        context_helper: "RunContextHelper",
    ):
        time_axis = np.arange(rectified.shape[1]) / context_helper.sampling_rate
        time_window = self.plot_time_window
        num_samples = int(time_window * context_helper.sampling_rate)
        start = int(rectified.shape[1] / 2)
        plt.figure(figsize=(12, 5))
        plt.plot(
            time_axis[start : start + num_samples],
            rectified[channel, start : start + num_samples],
            label="Rectified Signal",
            linewidth=2,
        )
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title("Rectified Signal")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()

    def process(
        self, input: np.ndarray, context_helper: "RunContextHelper"
    ) -> np.ndarray:
        rectified = self.ihc_rectifier(input, self.mode, self.sharpness)

        if context_helper.should_save_plots():
            self._plot_rectified(rectified, self.plot_channel, context_helper)

        return rectified
