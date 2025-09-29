from typing import Any, Literal, Optional

import numpy as np
from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.utils.audio_generator import generate_tone
from auditory_model.src.utils.wav_validator import WaveFileHolder

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


REFERENCE_DB_LEVEL = 50
# 0 db SPL
REFERENCE_DB_SPL_LEVEL = 20e-6
DEFAULT_PURE_TONE_DURATION_IN_S = 1.0


class PreprocessLoadAudioLibrosa(AuditoryModule):
    module_name: Literal["PreprocessLoadAudioModule"] = "PreprocessLoadAudioModule"

    add_empty_sound_before_in_ms: Optional[int] = None
    add_empty_sound_after_in_ms: Optional[int] = None

    take_only_first_x_ms: Optional[int] = None

    use_db_spl_scaling: bool = False

    db_level: float = REFERENCE_DB_LEVEL

    def scale_amplitude_according_to_db(self, y: np.ndarray) -> np.ndarray:
        """
        Ensures audio is between 1 and -1 then scales.

        Scales waveform `x` such that `reference_db` maps to gain 1.0.

        DB: 10 log_10(P/P_0)
        For root-power field quantities: DB = 10 log_10(F²/F²_0) db = 20 log_10(F/F_0)
        """

        y_min = np.min(y)
        y_max = np.max(y)
        y = 2 * (y / (y_max - y_min))
        gain = 10 ** ((self.db_level - REFERENCE_DB_LEVEL) / 20)
        return y * gain

    def scale_amplitude_db_SPL(self, y: np.ndarray) -> np.ndarray:
        """
        Normalizes the audio waveform to the range [-1, 1], then scales it
        according to the desired sound pressure level in dB SPL.

        This uses the relation:
            amplitude = REFERENCE_DB_SPL_LEVEL * 10 ** (dB_SPL / 20)

        So that a signal scaled to 0 dB SPL has a peak amplitude of 20 µPa.
        """
        # Normalize to [-1, 1]
        y = y / np.max(np.abs(y))

        # Compute desired peak amplitude for given dB level
        target_amplitude = REFERENCE_DB_SPL_LEVEL * 10 ** (self.db_level / 20)

        return y * target_amplitude

    def scale_amplitude_db_SPL_rms(self, y: np.ndarray) -> np.ndarray:
        """
        Scales the audio waveform to match a specified dB SPL level using RMS normalization.

        This method computes the root mean square (RMS) of the audio signal and scales it
        such that the RMS corresponds to the desired dB SPL level.
        """

        # calculate the RMS of the audio signal
        rms = np.sqrt(np.mean(y**2))
        if rms == 0:
            raise ValueError("Input signal has zero RMS amplitude.")

        # Normalize signal to RMS = 1
        y = y / rms

        # Compute desired RMS amplitude for given dB level
        target_rms = REFERENCE_DB_SPL_LEVEL * 10 ** (self.db_level / 20)

        return y * target_rms

    def process(self, input: Any, context_helper: "RunContextHelper") -> Any:
        if isinstance(input, WaveFileHolder):
            y, sr = input.load_librosa(context_helper.sampling_rate)
            assert sr == context_helper.sampling_rate, (
                "Sampling rate mismatch: input audio must match context sampling rate"
            )
        elif isinstance(input, int):
            context_helper.log(f"Generating a pure tone with frequency {input}")
            y = generate_tone(
                input, DEFAULT_PURE_TONE_DURATION_IN_S, context_helper.sampling_rate
            )
        else:
            raise ValueError(
                f"Input must either be an WaveFileHolder or a single int that is interpreted as a pure tone frequency. Instead got: {input}"
            )
        if self.take_only_first_x_ms is not None:
            y = y[
                : int((self.take_only_first_x_ms / 1000) * context_helper.sampling_rate)
            ]

        if self.use_db_spl_scaling:
            y = self.scale_amplitude_db_SPL_rms(y)
        else:
            y = self.scale_amplitude_according_to_db(y)

        if self.add_empty_sound_before_in_ms:
            samples_per_ms = context_helper.sampling_rate / 1000
            assert isinstance(y, np.ndarray)
            y = np.pad(y, (int(samples_per_ms * self.add_empty_sound_before_in_ms), 0))

        if self.add_empty_sound_after_in_ms:
            samples_per_ms = context_helper.sampling_rate / 1000
            assert isinstance(y, np.ndarray)
            y = np.pad(y, (0, int(samples_per_ms * self.add_empty_sound_after_in_ms)))

        return y
