from scipy.signal import butter, lfilter, sosfilt


def apply_butterworth_filter(
    signal, fs, order=4, btype="lowpass", cutoff=None, method="auto"
):
    """
    Apply a Butterworth filter (lowpass, highpass, bandpass, or bandstop) to the input signal.

    Parameters:
        signal (array): Input signal to filter.
        fs (float): Sampling rate (Hz).
        order (int): Filter order.
        btype (str): Filter type: 'lowpass', 'highpass', 'bandpass', or 'bandstop'.
        cutoff (float/int) or (list/tuple): Cutoff frequency/frequencies in Hz.
            For 'lowpass' and 'highpass', provide a single float/int.
            For 'bandpass' and 'bandstop', provide a list or tuple like [low, high].
        method (str): 'auto', 'lfilter', or 'sosfilt'.
                      'auto' picks 'lfilter' if order <=4 else 'sosfilt'.

    Returns:
        filtered_signal (array): Filtered output signal.
    """
    if cutoff is None:
        raise ValueError("Cutoff frequency/frequencies must be specified")

    # Validate cutoff type and btype compatibility
    if isinstance(cutoff, (int, float)):
        cutoff = float(cutoff)
        valid_btypes_single = ["lowpass", "highpass"]
        if btype not in valid_btypes_single:
            raise ValueError(
                f"For single cutoff frequency, btype must be one of {valid_btypes_single}, got '{btype}'"
            )
        if cutoff <= 0:
            raise ValueError("Cutoff frequency must be positive")

    elif isinstance(cutoff, (tuple, list)) and len(cutoff) == 2:
        cutoff = tuple(float(f) for f in cutoff)
        valid_btypes_dual = ["bandpass", "bandstop"]
        if btype not in valid_btypes_dual:
            raise ValueError(
                f"For dual cutoff frequencies, btype must be one of {valid_btypes_dual}, got '{btype}'"
            )
        if cutoff[0] <= 0 or cutoff[1] <= 0:
            raise ValueError("Both cutoff frequencies must be positive")
        if cutoff[0] >= cutoff[1]:
            raise ValueError(
                "First cutoff frequency must be less than second cutoff frequency"
            )

    else:
        raise ValueError(
            "Cutoff must be a single number (float/int) or a tuple/list of two numbers"
        )

    if method == "auto":
        method = "lfilter" if order <= 4 else "sosfilt"

    if method == "lfilter":
        b, a = butter(order, cutoff, fs=fs, btype=btype)
        return lfilter(b, a, signal)
    elif method == "sosfilt":
        sos = butter(order, cutoff, fs=fs, btype=btype, output="sos")
        return sosfilt(sos, signal)
    else:
        raise ValueError("Method must be one of 'auto', 'lfilter', or 'sosfilt'")
