from typing import Any, Literal

import numpy as np
from auditory_model.src.modules.base import AuditoryModule
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class AggregatePerChannel(AuditoryModule):
    """
    Assumes the input is a list of length n of 2d numpy arrays of shape (channels, samples)

    Turn data into list of length channels with 2d numpy array of shape (length, samples)
    """

    module_name: Literal["Aggregate per Channel"] = "Aggregate per Channel"

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        if len(input) == 0:
            return input

        if isinstance(input, np.ndarray):
            assert input.ndim >= 2, f"Must have a dim >= 2. Received: {input.shape}"
            channels = input.shape[1]
        elif isinstance(input, list):
            assert isinstance(input[0], list) or isinstance(input[0], np.ndarray), (
                "Sub item must be list or np array"
            )
            channels = len(input[0])
        else:
            raise ValueError("Must be list or nparray")

        temp_per_channel: list[list] = [[] for _ in range(channels)]
        for _, x in enumerate(input):
            for j, x_j in enumerate(x):
                temp_per_channel[j].append(x_j)

        np_output_per_channel: list = []
        for x in temp_per_channel:
            np_output_per_channel.append(x)

        return np.array(np_output_per_channel)


class SelectAttributeFromDict(AuditoryModule):
    module_name: Literal["Select from dict"] = "Select from dict"

    attribute_key: str

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        return input.get(self.attribute_key)
