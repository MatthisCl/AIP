from typing import Any, Literal, Optional

from tqdm import tqdm
from auditory_model.src.logs import LogLevel
from auditory_model.src.modules.base import AuditoryModule

from auditory_model.src.run_context_helper import RunContextHelper
from concurrent.futures import ProcessPoolExecutor, as_completed


class SampleRunGenerator(AuditoryModule):
    """
    Run the sub modules in parallel until it generates n_samples.

    Returns a list of length n_samples
    """

    sub_modules: list[AuditoryModule]
    aggregation_module: Optional[AuditoryModule] = None

    n_samples: int = 20
    max_workers: int = 8

    module_name: Literal["SampleGenerator"] = "SampleGenerator"

    def process(self, input: Any, context_helper: RunContextHelper) -> Any:
        results = []
        previous_log_level = context_helper.get_log_level()
        context_helper.set_log_level(LogLevel.WARNINGS)
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [
                executor.submit(self._execute_sub_modules, input, context_helper)
                for _ in range(self.n_samples)
            ]
            for f in tqdm(as_completed(futures), total=len(futures)):
                results.append(f.result())
            context_helper.set_log_level(previous_log_level)

            if self.aggregation_module:
                return self.aggregation_module.process(results, context_helper)
            return results

    def _execute_sub_modules(self, input: Any, context_helper: RunContextHelper) -> Any:
        output = input
        for module in self.sub_modules:
            output = module.process(output, context_helper)
        return output
