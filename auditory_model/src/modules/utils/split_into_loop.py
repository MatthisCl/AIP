from typing import Any, Literal, Optional, Sequence

import numpy as np
from auditory_model.src.modules.base import AuditoryModule
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class SplitIntoLoop(AuditoryModule):
    start: int = 0
    stop: int
    """Exclusive end"""

    sub_modules: list[AuditoryModule]
    combiner_module: Optional[AuditoryModule] = None

    module_name: Literal["SplitIntoLoopModule"] = "SplitIntoLoopModule"

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        outputs = []
        for i in range(self.start, self.stop):
            output = input
            for module in self.sub_modules:
                loop_context = context_helper.clone()
                loop_context.setup_loop(i, self.start, self.stop)
                output = module.process(output, loop_context)
            outputs.append(output)

        if self.combiner_module is not None:
            return self.combiner_module.process(outputs, context_helper)
        return None


class ProcessSequenceItems(AuditoryModule):
    """
    Process each item in a sequence (list or numpy array) individually through submodules.

    For example, given input [1, 2, 3], each submodule will process 1, 2, and 3 individually.
    The results can optionally be combined using a combiner module.
    """

    sub_modules: list[AuditoryModule]
    combiner_module: Optional[AuditoryModule] = None

    module_name: Literal["ProcessSequenceItems"] = "ProcessSequenceItems"

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        outputs = []
        input_length: int = 0

        if isinstance(input, Sequence):
            input_length = len(input)
        elif isinstance(input, np.ndarray):
            input_length = input.shape[0]
            assert isinstance(input_length, int), "Length detection of ndarray failed"
        else:
            raise ValueError("Provided input is not of type Sequence or np.ndarray")

        for i in range(input_length):
            output = input[i]
            for module in self.sub_modules:
                loop_context = context_helper.clone()
                loop_context.setup_loop(i, 0, input_length)
                output = module.process(output, loop_context)
            outputs.append(output)

        if self.combiner_module is not None:
            return self.combiner_module.process(outputs, context_helper)
        return outputs
