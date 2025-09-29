import numpy as np


def erb_general_form(f: float, EarQ: float, minBW: float, order: int) -> float:
    """
    Calculate the ERB (Equivalent Rectangular Bandwidth) using the general form.
    Proposed in cite (https://www.semanticscholar.org/paper/An-Efficient-Implementation-of-the-Auditory-Filter-Slaney/d79e44e2635674e2c767c2da238796eb594fdbbc) page 2.

    Parameters:
        f (float): Frequency in Hz.
        EarQ (float): Quality factor of the auditory filter.
        minBW (float): Minimum bandwidth in Hz for low frequency channels.
        order (int): Order of the filter.

    Returns:
        float: The ERB value for the given frequency.
    """
    return ((f / EarQ) ** order + minBW**order) ** (1 / order)


def erb_glasberg(f: float):
    """
    Calculate the ERB (Equivalent Rectangular Bandwidth) using Glasberg and Moore's parameters.
    Proposed in cite (https://www.semanticscholar.org/paper/Derivation-of-auditory-filter-shapes-from-data-Glasberg-Moore/b33c93114e079ea7a93f42dc516ade92aade5390) page 114

    """

    EarQ = 1000 / (24.7 * 4.37)
    minBW = 24.7
    order = 1

    return erb_general_form(f, EarQ, minBW, order)


def channel_spacing_general_form(
    f_max: int, f_min: int, stepfactor: float, EarQ: float, minBW: float
) -> np.ndarray:
    """
    Generate center frequencies for auditory channels using the general form of ERB.

    Parameters:
        f_max (int): Maximum frequency in Hz.
        f_min (int): Minimum frequency in Hz.
        stepfactor (float): overlap factor for channel spacing, 1.0 for no overlap and no gaps, smaller values for more overlap.
        EarQ (float): Quality factor of the auditory filter.
        minBW (float): Minimum bandwidth in Hz
    """
    # Compute top and bottom positions on the cochlear map
    top_pos = np.log(f_max + EarQ * minBW)
    bottom_pos = np.log(f_min + EarQ * minBW)

    # Number of channels determined by how many steps fit between limits
    total_distance = EarQ * (top_pos - bottom_pos) / stepfactor
    num_channels = int(np.floor(total_distance))

    # Cochlear positions linearly spaced (high to low)
    positions = np.linspace(bottom_pos, top_pos, num_channels)

    # Invert the mapping to get center frequencies
    center_frequencies = np.exp(positions) - EarQ * minBW

    return center_frequencies.astype(int)


def center_frequencies_glasberg(
    f_max: int, f_min: int, num_channels: int, stepfactor: float = 1.0
) -> np.ndarray:
    assert num_channels == 40, ValueError(
        "This function is designed for 40 channels only, change the stepfactor to adjust the number of channels."
    )
    EarQ = 1000 / (24.7 * 4.37)
    minBW = 24.7

    return channel_spacing_general_form(f_max, f_min, stepfactor, EarQ, minBW)


def erb_space(f_min: float, f_max: float, num_channels: int) -> np.ndarray:
    """
    Create logarithmic distributed frequencies based on ERB-Scale.
    """
    erb_min = 21.4 * np.log10(4.37 * f_min / 1000 + 1)
    erb_max = 21.4 * np.log10(4.37 * f_max / 1000 + 1)

    erb_points = np.linspace(erb_min, erb_max, num_channels)

    # Retransformation to Hz
    frequencies = 1000 * ((10 ** (erb_points / 21.4)) - 1) / 4.37

    return frequencies


def min_max_normalization(input: np.ndarray):
    min_val = np.min(input)
    max_val = np.max(input)

    return 2 * (input - min_val) / (max_val - min_val) - 1
