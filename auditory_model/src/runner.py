from auditory_model.src.modules.neurons.izhikevich_fast import (
    MultiChannelFastIzhikevichModel,
)
from pydantic import BaseModel, ConfigDict, Field
from typing import Annotated, Any, List, Literal, Optional, Self, Union

from auditory_model.src.logs import LogLevel
from auditory_model.src.modules.bandpass_filter import (
    BandpassFilterBankModule,
    ScipyBandpassFilterBankModule,
)
from auditory_model.src.modules.gammatone_filterbank import GammatoneFilterbank
from auditory_model.src.modules.hair_cells import (
    RectificationModule,
    TemporalAdaptionModule,
    HairCellModule,
    OHCModule,
    MembranePotentialModule,
)
from auditory_model.src.modules.neurons.izhikevich import (
    MultiChannelIzhikevichModel,
    IzhikevichModel,
)
from auditory_model.src.modules.neurons.spike_detection import (
    SpikeStatistics,
    SpikeThresholding,
    ConstantSpikeThresholding,
)
from auditory_model.src.modules.plots.psth import HistogramPlotter
from auditory_model.src.modules.plots.multi_psth import MultiHistogramPlotter
from auditory_model.src.modules.preprocess import PreprocessLoadAudioLibrosa
from auditory_model.src.modules.spectogram import (
    SpectrogramModule,
    ScipySpectrogramModule,
)
from auditory_model.src.modules.spike_generation import (
    SpikeGenerationModule,
    LeakyIntegrateAndFireNeuronModule,
)
from auditory_model.src.modules.utils.aggregation import (
    AggregatePerChannel,
    SelectAttributeFromDict,
)
from auditory_model.src.modules.utils.sample_generator import SampleRunGenerator
from auditory_model.src.modules.utils.split_into_loop import (
    ProcessSequenceItems,
    SplitIntoLoop,
)
from auditory_model.src.modules.utils.transform_to_numpy import LoadAsNumpyArray
from auditory_model.src.modules.utils.caching_module import OutputCachingModule
from auditory_model.src.utils.wav_validator import WaveFileHolder
from auditory_model.src.modules.neurons.normalize_audio import NormalizeAudioToVoltage
from auditory_model.src.modules.plots.plot_raw_signal import PlotRawSignal
from auditory_model.src.run_context_helper import RunContextHelper

from auditory_model.tests.test_modules import DoubleModule, SumCombiner

PipelineModule = Annotated[
    Union[
        SpectrogramModule,
        BandpassFilterBankModule,
        SpikeGenerationModule,
        ScipySpectrogramModule,
        ScipyBandpassFilterBankModule,
        LeakyIntegrateAndFireNeuronModule,
        MultiChannelIzhikevichModel,
        PreprocessLoadAudioLibrosa,
        NormalizeAudioToVoltage,
        GammatoneFilterbank,
        HairCellModule,
        SplitIntoLoop,
        PlotRawSignal,
        IzhikevichModel,
        MultiChannelFastIzhikevichModel,
        RectificationModule,
        TemporalAdaptionModule,
        MembranePotentialModule,
        OHCModule,
        SampleRunGenerator,
        HistogramPlotter,
        MultiHistogramPlotter,
        AggregatePerChannel,
        ProcessSequenceItems,
        SpikeThresholding,
        SpikeStatistics,
        ConstantSpikeThresholding,
        LoadAsNumpyArray,
        SelectAttributeFromDict,
        OutputCachingModule,
        # TEST MODULES
        DoubleModule,
        SumCombiner,
    ],  # add more modules here
    Field(discriminator="module_name"),
]

POSSIBLE_SOUNDS = Union[
    Literal["sounds/pure_440.wav"],
    Literal["sounds/tones.wav"],
    Literal["sounds/clean_sound.wav"],
    Literal["sounds/random_sound.wav"],
    Literal["sounds/sine_sweep_20_to_20k.wav"],
    Literal["sounds/thunder.wav"],
    Literal["sounds/kaka_parrot.wav"],
    Literal["sounds/mario_goetze.wav"],
    Literal["sounds/kuckuck.wav"],
    Literal["sounds/applepay.wav"],
]


class Config(BaseModel):
    audio_file: Optional[Union[POSSIBLE_SOUNDS, str]] = None
    pure_tone_frequency: Optional[int] = None
    run_name: Optional[str] = None
    sampling_rate: int = 40_000
    f_min: int = 20
    f_max: int = 20_000
    num_channels: int = 40
    pipeline: List[PipelineModule]
    model_config = ConfigDict(arbitrary_types_allowed=True)

    log_level: LogLevel = LogLevel.INFO
    save_plots: bool = True

    def run(self) -> Any:
        assert self.audio_file is not None or self.pure_tone_frequency is not None, (
            "You must either give an audio file or set a pure tone frequency"
        )
        if self.audio_file is not None:
            signal = WaveFileHolder(self.audio_file)
        else:
            signal = self.pure_tone_frequency
        context_helper = RunContextHelper()
        context_helper.setup(self)

        for module in self.pipeline:
            signal = module.process(signal, context_helper)  # type: ignore
        return signal

    def suppress_outputs(self) -> Self:
        """
        Removes non warning, error logging statements and any charts
        """
        self.log_level = LogLevel.WARNINGS
        self.save_plots = False
        return self
