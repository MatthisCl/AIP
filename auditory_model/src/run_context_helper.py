from typing import Optional
from pathlib import Path
import os
from datetime import datetime
from typing import TYPE_CHECKING

from auditory_model.src.logs import LogLevel

if TYPE_CHECKING:
    from auditory_model.src.runner import Config

ROOT_PATH = Path.joinpath(Path.cwd(), "runs")


class RunContextHelper:
    sampling_rate: int
    _is_in_loop: bool = False
    _loop_index: Optional[int] = None
    _loop_start: Optional[int] = None
    _loop_end: Optional[int] = None

    @property
    def name(self) -> str:
        return self.raw_name

    def log(self, message: str, log_level: "LogLevel" = LogLevel.INFO) -> None:
        if log_level >= self.get_log_level():
            print(message)

    def should_save_plots(self) -> bool:
        return self.run_config.save_plots

    def get_log_level(self) -> LogLevel:
        return self.run_config.log_level

    def set_log_level(self, log_level: LogLevel) -> None:
        self.run_config.log_level = log_level

    def get_base_file_path(self, path: str) -> Path:
        prefix = ""
        base_name, extension = os.path.splitext(path)
        if self.is_in_loop():
            loop_folder = Path.joinpath(ROOT_PATH, self.name, base_name)
            os.makedirs(loop_folder, exist_ok=True)
            return Path.joinpath(
                loop_folder, f"loop-{self.get_loop_parameters()[0]}{extension}"
            )
        return Path.joinpath(ROOT_PATH, self.name, Path(prefix + path))

    def generate_random_name(self):
        return f"run-{datetime.strftime(datetime.now(), '%d%m%Y%H%M%S')}"

    def dump_config(self, config: "Config") -> None:
        raw_config = config.model_dump_json(indent=2, by_alias=True)
        self.log(raw_config)
        with open(self.get_base_file_path("config.json"), "w") as f:
            f.write(raw_config)

    def is_in_loop(self):
        return self._is_in_loop

    def setup_loop(self, current_index: int, start: int, stop: int) -> None:
        self._loop_index = current_index
        self._loop_start = start
        self._loop_end = stop
        self._is_in_loop = True

    def get_loop_parameters(self) -> tuple[int, int, int]:
        assert self._loop_start is not None
        assert self._loop_index is not None
        assert self._loop_end is not None

        return self._loop_index, self._loop_start, self._loop_end

    def setup(self, config: "Config", write_config_to_disk: bool = True):
        self.run_config = config
        self.raw_name = config.run_name or self.generate_random_name()
        self.sampling_rate = config.sampling_rate
        self.f_min = config.f_min
        self.f_max = config.f_max
        self.num_channels = config.num_channels
        base_dir = self.get_base_file_path("")
        if write_config_to_disk:
            os.makedirs(base_dir, exist_ok=True)
            self.dump_config(config)

    def clone(self) -> "RunContextHelper":
        new_helper = RunContextHelper()
        new_helper.setup(self.run_config, write_config_to_disk=False)
        return new_helper
