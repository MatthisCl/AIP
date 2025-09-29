from typing import Any, Literal

import numpy as np
from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.run_context_helper import RunContextHelper


class LoadAsNumpyArray(AuditoryModule):
    """
    Performs np.array on data
    """

    module_name: Literal["np array loader"] = "np array loader"

    def process(self, input: Any, context_helper: RunContextHelper) -> Any:
        print(input)
        return np.array(input)
