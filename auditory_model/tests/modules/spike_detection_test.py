import numpy as np
from unittest.mock import Mock
from auditory_model.src.modules.neurons.spike_detection import SpikeStatistics


class TestSpikeStatistics:
    def test_calculate_minimum_refactory_period_for_one_channel(self):
        """Test the refractory period calculation with a simple spike pattern"""
        # Create a mock context helper
        context_helper = Mock()
        context_helper.sampling_rate = 1000  # 1000 Hz sampling rate

        # Create spike statistics instance
        spike_stats = SpikeStatistics()

        # Test case 1: Simple spike pattern with known intervals
        # Spikes at indices: 100, 150, 200 (intervals: 50, 50 samples)
        # At 1000 Hz, 50 samples = 50ms
        spike_array = np.zeros(300)
        spike_array[100] = 1
        spike_array[150] = 1
        spike_array[200] = 1

        result = spike_stats._calculate_minimum_refactory_period_for_one_channel(
            spike_array, context_helper
        )

        # Expected: 50 samples / 1000 Hz * 1000 ms = 50 ms
        assert result == 50.0, f"Expected 50.0 ms, got {result}"

        # Test case 2: Different intervals, minimum should be returned
        # Spikes at indices: 0, 10, 100 (intervals: 10, 90 samples)
        # Minimum interval: 10 samples = 10ms at 1000 Hz
        spike_array2 = np.zeros(150)
        spike_array2[0] = 1
        spike_array2[10] = 1
        spike_array2[100] = 1

        result2 = spike_stats._calculate_minimum_refactory_period_for_one_channel(
            spike_array2, context_helper
        )

        # Expected: 10 samples / 1000 Hz * 1000 ms = 10 ms
        assert result2 == 10.0, f"Expected 10.0 ms, got {result2}"

        # Test case 3: Single spike should return infinity
        spike_array3 = np.zeros(100)
        spike_array3[50] = 1

        result3 = spike_stats._calculate_minimum_refactory_period_for_one_channel(
            spike_array3, context_helper
        )

        assert result3 == float("inf"), f"Expected inf, got {result3}"

        # Test case 4: No spikes should return infinity
        spike_array4 = np.zeros(100)

        result4 = spike_stats._calculate_minimum_refactory_period_for_one_channel(
            spike_array4, context_helper
        )

        assert result4 == float("inf"), f"Expected inf, got {result4}"
