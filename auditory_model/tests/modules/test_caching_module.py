import os
import tempfile
import pickle
import numpy as np
from typing import Any, TYPE_CHECKING
from unittest.mock import Mock, patch

from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.modules.utils.caching_module import OutputCachingModule

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class DummyAddOneModule(AuditoryModule):
    """Dummy module that adds 1 to input."""

    module_name: str = "DummyAddOneModule"

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        if isinstance(input, (int, float)):
            return input + 1
        elif isinstance(input, np.ndarray):
            return input + 1
        else:
            return f"{input}_processed"


class DummyMultiplyModule(AuditoryModule):
    """Dummy module that multiplies input by 2."""

    multiplier: int = 2
    module_name: str = "DummyMultiplyModule"

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        if isinstance(input, (int, float)):
            return input * self.multiplier
        elif isinstance(input, np.ndarray):
            return input * self.multiplier
        else:
            return f"{input}_multiplied"


class DummyDictModule(AuditoryModule):
    """Dummy module that wraps input in a dictionary."""

    module_name: str = "DummyDictModule"

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        return {
            "original": input,
            "processed": True,
            "metadata": {"shape": getattr(input, "shape", None)},
        }


class TestOutputCachingModule:
    """Test suite for OutputCachingModule."""

    def setup_method(self):
        """Set up test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.context_helper = Mock()
        self.context_helper.get_base_file_path = Mock(
            side_effect=lambda x: os.path.join(self.temp_dir, x)
        )
        self.context_helper.log = Mock()

    def teardown_method(self):
        """Clean up test environment."""
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cache_miss_then_hit_with_numeric_input(self):
        """Test cache miss on first run, then cache hit on second run."""
        # Setup
        sub_modules = [DummyAddOneModule(), DummyMultiplyModule(multiplier=3)]
        caching_module = OutputCachingModule(
            sub_modules=sub_modules, cache_file_path="test_cache.pkl"
        )

        input_value = 5
        expected_output = (5 + 1) * 3  # 18

        # First run - cache miss
        result1 = caching_module.process(input_value, self.context_helper)

        assert result1 == expected_output
        assert self.context_helper.log.call_count >= 2  # Processing and caching logs

        # Verify cache file was created
        cache_file = os.path.join(self.temp_dir, "test_cache.pkl")
        assert os.path.exists(cache_file)

        # Second run - cache hit
        self.context_helper.log.reset_mock()
        result2 = caching_module.process(input_value, self.context_helper)

        assert result2 == expected_output
        assert result1 == result2
        # Should have logged loading from cache
        self.context_helper.log.assert_called_with(f"Loading from cache: {cache_file}")

    def test_cache_with_numpy_array(self):
        """Test caching with numpy array input."""
        # Setup
        sub_modules = [DummyAddOneModule(), DummyMultiplyModule(multiplier=2)]
        caching_module = OutputCachingModule(
            sub_modules=sub_modules, cache_file_path="numpy_cache.pkl"
        )

        input_array = np.array([1, 2, 3, 4])
        expected_output = (input_array + 1) * 2  # [4, 6, 8, 10]

        # First run
        result1 = caching_module.process(input_array, self.context_helper)
        np.testing.assert_array_equal(result1, expected_output)

        # Second run - should load from cache
        result2 = caching_module.process(input_array, self.context_helper)
        np.testing.assert_array_equal(result2, expected_output)
        np.testing.assert_array_equal(result1, result2)

    def test_cache_with_dictionary_output(self):
        """Test caching with dictionary output."""
        # Setup
        sub_modules = [DummyDictModule()]
        caching_module = OutputCachingModule(
            sub_modules=sub_modules, cache_file_path="dict_cache.pkl"
        )

        input_data = np.array([10, 20, 30])

        # First run
        result1 = caching_module.process(input_data, self.context_helper)

        assert isinstance(result1, dict)
        assert result1["processed"] is True
        assert result1["metadata"]["shape"] == (3,)
        np.testing.assert_array_equal(result1["original"], input_data)

        # Second run - should load from cache
        result2 = caching_module.process(input_data, self.context_helper)

        # Compare dictionary structure and values
        assert isinstance(result2, dict)
        assert result1["processed"] == result2["processed"]
        assert result1["metadata"] == result2["metadata"]
        np.testing.assert_array_equal(result1["original"], result2["original"])

    def test_default_cache_file_path(self):
        """Test default cache file path when none specified."""
        # Setup
        sub_modules = [DummyAddOneModule()]
        caching_module = OutputCachingModule(sub_modules=sub_modules)

        # Process
        result = caching_module.process(42, self.context_helper)

        # Verify
        assert result == 43
        self.context_helper.get_base_file_path.assert_called_with("cache.pkl")

    def test_corrupted_cache_handling(self):
        """Test handling of corrupted cache files."""
        # Setup
        sub_modules = [DummyAddOneModule()]
        caching_module = OutputCachingModule(
            sub_modules=sub_modules, cache_file_path="corrupted_cache.pkl"
        )

        # Create a corrupted cache file
        cache_file = os.path.join(self.temp_dir, "corrupted_cache.pkl")
        with open(cache_file, "w") as f:
            f.write("This is not a valid pickle file")

        # Process - should handle corruption gracefully
        result = caching_module.process(10, self.context_helper)

        # Should process normally and create new cache
        assert result == 11
        assert os.path.exists(cache_file)

        # Verify new cache works
        with open(cache_file, "rb") as f:
            cached_data = pickle.load(f)
        assert cached_data == 11

    def test_directory_creation(self):
        """Test that cache directory is created if it doesn't exist."""
        # Setup with nested directory path
        nested_cache_path = "nested/directory/cache.pkl"
        sub_modules = [DummyAddOneModule()]
        caching_module = OutputCachingModule(
            sub_modules=sub_modules, cache_file_path=nested_cache_path
        )

        # Process
        result = caching_module.process(5, self.context_helper)

        # Verify
        assert result == 6
        cache_file = os.path.join(self.temp_dir, nested_cache_path)
        assert os.path.exists(cache_file)
        assert os.path.exists(os.path.dirname(cache_file))

    def test_multiple_sub_modules(self):
        """Test with multiple sub-modules in sequence."""
        # Setup
        sub_modules = [
            DummyAddOneModule(),
            DummyMultiplyModule(multiplier=2),
            DummyAddOneModule(),
            DummyMultiplyModule(multiplier=3),
        ]
        caching_module = OutputCachingModule(
            sub_modules=sub_modules, cache_file_path="multi_module_cache.pkl"
        )

        input_value = 1
        # Process: 1 -> 2 -> 4 -> 5 -> 15
        expected_output = ((1 + 1) * 2 + 1) * 3  # 15

        result = caching_module.process(input_value, self.context_helper)
        assert result == expected_output

    def test_empty_sub_modules_list(self):
        """Test with empty sub-modules list."""
        # Setup
        caching_module = OutputCachingModule(
            sub_modules=[], cache_file_path="empty_cache.pkl"
        )

        input_value = "test_input"

        # Process - should return input unchanged
        result = caching_module.process(input_value, self.context_helper)
        assert result == input_value

    @patch("auditory_model.src.modules.utils.caching_module.pickle.dump")
    def test_cache_save_failure_handling(self, mock_dump):
        """Test handling of cache save failures."""
        # Setup
        mock_dump.side_effect = pickle.PicklingError("Test pickling error")

        sub_modules = [DummyAddOneModule()]
        caching_module = OutputCachingModule(
            sub_modules=sub_modules, cache_file_path="failing_cache.pkl"
        )

        # Process - should handle save failure gracefully
        with patch("builtins.print") as mock_print:
            result = caching_module.process(5, self.context_helper)

        # Should still return correct result
        assert result == 6

        # Should have printed warning
        mock_print.assert_called_once()
        assert "Warning: Failed to cache output" in mock_print.call_args[0][0]

    def test_complex_data_structure_caching(self):
        """Test caching of complex nested data structures."""
        # Setup
        sub_modules = [DummyDictModule()]
        caching_module = OutputCachingModule(
            sub_modules=sub_modules, cache_file_path="complex_cache.pkl"
        )

        # Complex input
        complex_input = {
            "arrays": [np.array([1, 2, 3]), np.array([4, 5, 6])],
            "nested": {"a": 1, "b": [2, 3, 4]},
            "tuple": (7, 8, 9),
        }

        # First run
        result1 = caching_module.process(complex_input, self.context_helper)

        # Second run - should load from cache
        result2 = caching_module.process(complex_input, self.context_helper)

        # Compare results
        assert result1["processed"] == result2["processed"]
        assert result1["original"]["nested"] == result2["original"]["nested"]
        assert result1["original"]["tuple"] == result2["original"]["tuple"]

        # Check arrays separately
        for arr1, arr2 in zip(
            result1["original"]["arrays"], result2["original"]["arrays"]
        ):
            np.testing.assert_array_equal(arr1, arr2)
