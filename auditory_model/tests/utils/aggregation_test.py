import numpy as np
import pytest
from auditory_model.src.modules.utils.aggregation import AggregatePerChannel
from auditory_model.src.runner import RunContextHelper


class TestAggregateModule:
    @pytest.fixture
    def module(self):
        return AggregatePerChannel()

    @pytest.fixture
    def context_helper(self):
        return RunContextHelper()

    def test_empty_input(self, module, context_helper):
        """Test that empty input list returns empty list"""
        input_data = []
        result = module.process(input_data, context_helper)
        assert isinstance(result, list)
        assert len(result) == 0

    def test_basic_functionality(self, module, context_helper):
        """Test basic aggregation functionality with valid input"""
        # Create test input: list of 3 arrays, each with 2 channels and 2 samples
        input_data = [
            np.array([[1, 2], [4, 5]]),  # First array: 2 channels, 2 samples
            np.array([[7, 8], [10, 11]]),  # Second array: 2 channels, 2 samples
            np.array([[13, 14], [16, 17]]),  # Third array: 2 channels, 2 samples
        ]

        result = module.process(input_data, context_helper)

        # Check output structure
        assert isinstance(result, np.ndarray)
        assert len(result) == 2  # Should have 2 channels

        # Check first channel aggregation (should contain all first rows)
        expected_channel1 = np.array(
            [
                [1, 2],  # from first array
                [7, 8],  # from second array
                [13, 14],  # from third array
            ]
        )
        np.testing.assert_array_equal(result[0], expected_channel1)

        # Check second channel aggregation (should contain all second rows)
        expected_channel2 = np.array(
            [
                [4, 5],  # from first array
                [10, 11],  # from second array
                [16, 17],  # from third array
            ]
        )
        np.testing.assert_array_equal(result[1], expected_channel2)

    def test_invalid_input_type(self, module, context_helper):
        """Test that non-list input raises assertion error"""
        with pytest.raises(AssertionError):
            module.process(np.array([1, 2, 3]), context_helper)

    def test_invalid_array_type(self, module, context_helper):
        """Test that list with non-numpy array elements raises assertion error"""
        with pytest.raises(AssertionError):
            module.process([1, 2, 3], context_helper)
