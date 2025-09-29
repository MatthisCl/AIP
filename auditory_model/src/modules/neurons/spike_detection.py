from typing import Any, Literal

import numpy as np
from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.modules.plots.plot_raw_signal import PlotRawSignal
from auditory_model.src.run_context_helper import RunContextHelper
import json


class SpikeThresholding(AuditoryModule):
    std_multiple_filter: float = 5
    """
    Any signal more than std_multiple_filter * std  above the mean are considered spikes
    """

    module_name: Literal["SpikeThresholding std"] = "SpikeThresholding std"
    plot_spikes_with_threshold: bool = False

    def process(self, input: Any, context_helper: RunContextHelper) -> Any:
        std = np.std(input)
        threshold = np.mean(input) + self.std_multiple_filter * std
        # First get the basic threshold detection
        spikes = np.array(input > threshold, dtype=np.float64)

        if self.plot_spikes_with_threshold:
            PlotRawSignal(
                file_name="spikes_with_threshold.png", y_line=threshold
            ).process(input, context_helper)

        # Find where transitions from 0->1 occur
        transitions = np.diff(spikes, prepend=0)
        # Keep only the first 1 in each sequence (where transition is 1)
        return (transitions == 1).astype(np.float64)


class ConstantSpikeThresholding(AuditoryModule):
    threshold_in_mv: float = 25
    module_name: Literal["SpikeThresholding constant"] = "SpikeThresholding constant"
    plot_spikes_with_threshold: bool = False

    def process(self, input: Any, context_helper: RunContextHelper) -> Any:
        threshold = self.threshold_in_mv
        spikes = np.array(input > threshold, dtype=np.float64)

        if context_helper.should_save_plots() and self.plot_spikes_with_threshold:
            PlotRawSignal(
                file_name="spikes_with_threshold.png", y_line=threshold
            ).process(input, context_helper)
        transitions = np.diff(spikes, prepend=0)
        return (transitions == 1).astype(np.float64)


class SpikeStatistics(AuditoryModule):
    module_name: Literal["spike statistics"] = "spike statistics"

    def _calculate_minimum_refactory_period_for_one_channel(
        self, input: np.ndarray, context_helper: RunContextHelper
    ) -> float:
        """
        Calculate the minimum refactory period for a single channel in milliseconds.
        """
        # Find all spike indices where input == 1
        spike_indices = np.where(input == 1)[0]

        # If we have less than 2 spikes, we can't calculate inter-spike intervals
        if len(spike_indices) < 2:
            return float("inf")

        # Calculate all inter-spike intervals at once
        inter_spike_intervals = np.diff(spike_indices)

        # Find the minimum interval
        min_refactory_period = np.min(inter_spike_intervals)

        # Convert to milliseconds
        return (min_refactory_period / context_helper.sampling_rate) * 1000

    def process(self, input: Any, context_helper: RunContextHelper) -> Any:
        assert isinstance(input, np.ndarray), (
            f"Spike Statistics Module expects np.ndarray input instead got: {type(input)}"
        )

        if input.ndim == 2:
            num_channels = input.shape[0]
            n_samples = input.shape[1]
            min_refactory_period = float("inf")
            for channel in range(num_channels):
                min_refactory_period = min(
                    min_refactory_period,
                    self._calculate_minimum_refactory_period_for_one_channel(
                        input[channel], context_helper
                    ),
                )
        elif input.ndim == 1:
            num_channels = 1
            n_samples = input.shape[0]
            min_refactory_period = (
                self._calculate_minimum_refactory_period_for_one_channel(
                    input, context_helper
                )
            )
        else:
            raise ValueError(
                f"Expected np array with 1 or 2 dimensions. But got shape: {input.shape}"
            )
        spike_count = np.count_nonzero(input)

        spikes_per_channel_per_second = spike_count / (
            num_channels * (n_samples / context_helper.sampling_rate)
        )

        stats = {
            "spikes_per_second": spikes_per_channel_per_second,
            "total_spike_count": spike_count,
            "min_refactory_period_in_ms": min_refactory_period,
        }

        context_helper.log(json.dumps(stats, indent=2))
        return stats
