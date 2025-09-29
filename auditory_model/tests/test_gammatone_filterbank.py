import numpy as np
import pytest
from unittest.mock import MagicMock

from auditory_model.src.modules.gammatone_filterbank import GammatoneFilterbank


@pytest.fixture
def mock_context_helper():
    """Provides a mock RunContextHelper for testing."""
    helper = MagicMock()
    helper.sampling_rate = 44100
    helper.num_channels = 30
    helper.f_min = 20
    helper.f_max = 20000
    helper.should_save_plots.return_value = False
    return helper


def test_gammatone_process_silence(mock_context_helper):
    """Tests that a silent input produces a silent output."""
    module = GammatoneFilterbank()
    sr = mock_context_helper.sampling_rate
    input_signal = np.zeros(sr)

    output = module.process(input_signal, mock_context_helper)

    assert np.all(output == 0)


def test_gammatone_delay_compensation_with_impulse(mock_context_helper):
    """
    Tests the delay compensation by checking the location of the peak response
    to a delayed impulse.
    """
    module = GammatoneFilterbank()
    sr = mock_context_helper.sampling_rate
    signal_length = sr
    impulse_location = signal_length // 2  # 500ms

    # Create an impulse signal
    input_signal = np.zeros(signal_length)
    input_signal[impulse_location] = 1.0

    output = module.process(input_signal, mock_context_helper)
    # Find the location of the peak energy in the output
    peak_energy_per_channel = np.argmax(np.abs(output), axis=1)
    # The peak of the filter response should occur very close to the
    # original impulse location, not significantly delayed.
    # We allow a small tolerance.
    for peak_location in peak_energy_per_channel:
        assert impulse_location == pytest.approx(
            peak_location, abs=0.025 * sr
        )  # Maximum 25ms error


def test_gammatone_output_shape(mock_context_helper):
    """
    Tests the output shape of the gammatone filterbank.
    """
    module = GammatoneFilterbank()
    sr = mock_context_helper.sampling_rate
    signal_length = sr
    impulse_location = signal_length // 2  # 500ms

    # Create an impulse signal
    input_signal = np.zeros(signal_length)
    input_signal[impulse_location] = 1.0

    output = module.process(input_signal, mock_context_helper)

    assert output.shape[1] == signal_length
