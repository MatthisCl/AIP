from typing import Any, Literal, Optional, TYPE_CHECKING, Sequence
import pickle
import os

from auditory_model.src.logs import LogLevel
from auditory_model.src.modules.base import AuditoryModule

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class OutputCachingModule(AuditoryModule):
    """
    Module that caches the output of its sub-modules to avoid recomputation.

    Uses Python's pickle module to serialize/deserialize arbitrary objects.
    Cache is stored as a pickle file at the specified path.
    """

    sub_modules: Sequence[AuditoryModule]
    cache_file_path: Optional[str] = None

    module_name: Literal["OutputCachingModule"] = "OutputCachingModule"

    def _get_cache_file_path(self, context_helper: "RunContextHelper") -> str:
        """Get the full path to the cache file."""
        if self.cache_file_path is None:
            return str(context_helper.get_base_file_path("cache.pkl"))
        return str(context_helper.get_base_file_path(self.cache_file_path))

    def _load_from_cache(
        self, cache_file_path: str, context_helper: "RunContextHelper"
    ) -> Any:
        """Load data from cache file."""
        try:
            with open(cache_file_path, "rb") as f:
                context_helper.log(f"Loading from cache: {cache_file_path}")
                return pickle.load(f)
        except (pickle.UnpicklingError, EOFError) as e:
            # If cache is corrupted, remove it and proceed without cache
            os.remove(cache_file_path)
            raise FileNotFoundError(f"Cache file was corrupted and removed: {e}")

    def _save_to_cache(self, data: Any, cache_file_path: str) -> None:
        """Save data to cache file."""
        # Ensure directory exists
        os.makedirs(os.path.dirname(cache_file_path), exist_ok=True)

        try:
            with open(cache_file_path, "wb") as f:
                pickle.dump(data, f)
        except (pickle.PicklingError, OSError) as e:
            # If caching fails, just log and continue
            print(f"Warning: Failed to cache output: {e}")

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        """Process input through sub-modules with caching."""
        cache_file_path = self._get_cache_file_path(context_helper)

        # Try to load from cache first
        if os.path.exists(cache_file_path):
            try:
                return self._load_from_cache(cache_file_path, context_helper)
            except FileNotFoundError as e:
                context_helper.log(
                    f"Cache file was corrupted and removed: {e}",
                    log_level=LogLevel.WARNINGS,
                )
                # Cache was corrupted and removed, proceed without cache
                pass

        # Process through sub-modules
        context_helper.log(f"Processing through {len(self.sub_modules)} sub-modules")
        output = input
        for sub_module in self.sub_modules:
            output = sub_module.process(output, context_helper)

        # Save to cache
        self._save_to_cache(output, cache_file_path)
        context_helper.log(f"Cached output to: {cache_file_path}")

        return output
