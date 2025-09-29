from abc import abstractmethod
from typing import Any
from pydantic import BaseModel
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class AuditoryModule(BaseModel):
    @abstractmethod
    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        pass
