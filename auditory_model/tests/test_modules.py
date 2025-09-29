from typing import Literal
from auditory_model.src.modules.base import AuditoryModule


class DoubleModule(AuditoryModule):
    module_name: Literal["Double"] = "Double"

    def process(self, input, context_helper):
        return input * 2


class SumCombiner(AuditoryModule):
    module_name: Literal["Sum"] = "Sum"

    def process(self, input, context_helper):
        return sum(input)
