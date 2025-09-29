import os
from typing import Tuple, Any, Optional

import librosa
from numpy import ndarray
from pathlib import Path

ROOT_PATH = Path.cwd()


class WaveFileHolder:
    def __init__(self, wav_audio_file_path: str) -> None:
        self.wav_audio_file_path = Path.joinpath(Path.cwd(), wav_audio_file_path)
        self.validate()

    def validate(self) -> None:
        assert str(self.wav_audio_file_path).endswith(".wav"), (
            "You must supply a .wav file"
        )
        assert os.path.exists(self.wav_audio_file_path), (
            f"File: {self.wav_audio_file_path} doesnt exist, pwd: {__file__}"
        )

    def load_librosa(
        self, sr: Optional[int] = None
    ) -> Tuple[ndarray[Any, Any], int | float]:
        return librosa.load(self.wav_audio_file_path, sr=sr)
