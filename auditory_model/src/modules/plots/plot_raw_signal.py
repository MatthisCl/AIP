from typing import Any, Literal, Optional
import numpy as np
import matplotlib.pyplot as plt
from auditory_model.src.modules.base import AuditoryModule
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class PlotRawSignal(AuditoryModule):
    module_name: Literal["PlotRawSignal"] = "PlotRawSignal"
    file_name: str = "raw_audio_signal.png"

    y_line: Optional[float] = None
    """
    Plots a horizontal y-line 
    """

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        if not context_helper.should_save_plots():
            return input

        assert isinstance(input, np.ndarray), "Input must be numpy array"
        y = input
        sr = context_helper.sampling_rate

        # Plot the raw audio signal
        _fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(np.linspace(0, stop=len(y) / sr, num=len(y)), y)
        plt.title("Raw Audio Signal")
        if self.y_line:
            x_min, x_max = ax.get_xlim()
            ax.hlines(
                y=[self.y_line], xmin=x_min, xmax=x_max, colors=["r"], linestyles="-"
            )

        plt.xlabel("Time [s]")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.savefig(context_helper.get_base_file_path(self.file_name))
        plt.close()

        return input
