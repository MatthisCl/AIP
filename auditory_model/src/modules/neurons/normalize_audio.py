from typing import Any, Literal
import numpy as np
from auditory_model.src.modules.base import AuditoryModule
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class NormalizeAudioToVoltage(AuditoryModule):
    module_name: Literal["NormalizeAudioToVoltage"] = "NormalizeAudioToVoltage"

    max_voltage_in_mV: float = 30
    """
    Maximum positive voltage level.
    """

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        assert isinstance(input, np.ndarray), "Input must be a numpy array"

        input = (input >= 0.0) * input
        I_min = np.min(input)
        I_max = np.max(input)
        I_normalized = ((input - I_min) / (I_max - I_min)) * self.max_voltage_in_mV

        return I_normalized
