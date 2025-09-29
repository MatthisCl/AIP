import numpy as np


def generate_tone(
    frequency: float, duration_in_s: float, sample_rate: int
) -> np.ndarray:
    """
    Generate a pure sine wave tone.

    Parameters:
        frequency (float): Frequency in Hz (e.g., 440 for A4)
        duration (float): Duration in seconds
        sample_rate (int): Samples per second
        filename (str or None): If given, saves to this path as a .wav file

    Returns:
        numpy.ndarray: The generated waveform
    """
    t = np.arange(0, duration_in_s, 1 / sample_rate)
    waveform = np.sin(2 * np.pi * frequency * t)
    return waveform
