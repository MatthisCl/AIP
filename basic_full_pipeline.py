from auditory_model.src.modules.neurons.izhikevich import MultiChannelIzhikevichModel
from auditory_model.src.modules.neurons.spike_detection import SpikeThresholding
from auditory_model.src.modules.plots.plot_raw_signal import PlotRawSignal
from auditory_model.src.modules.plots.psth import HistogramPlotter
from auditory_model.src.modules.preprocess import PreprocessLoadAudioLibrosa
from auditory_model.src.modules.neurons.normalize_audio import NormalizeAudioToVoltage
from auditory_model.src.modules.utils.aggregation import AggregatePerChannel
from auditory_model.src.modules.utils.sample_generator import SampleRunGenerator
from auditory_model.src.modules.utils.split_into_loop import ProcessSequenceItems
from auditory_model.src.runner import Config

"""
Config(
    audio_file="sounds/pure_440.wav",
    run_name="Izhikevich Neuron Model loop",
    pipeline=[
        PreprocessLoadAudioLibrosa(take_only_first_x_ms=200),
        NormalizeAudioToVoltage(max_voltage_in_mV=30),
        SampleRunGenerator(
            sub_modules=[
                MultiChannelIzhikevichModel(),
            ]
        ),
        AggregatePerChannel(),
        SplitIntoLoop(
            stop=1,
            sub_modules=[
                HistogramPlotter.psth(),
            ],
        ),
    ],
).run()

"""

Config(
    audio_file="sounds/pure_440.wav",
    run_name="Izhikevich Neuron Model loop",
    pipeline=[
        PreprocessLoadAudioLibrosa(),
        PlotRawSignal(),
        NormalizeAudioToVoltage(max_voltage_in_mV=30),
        PlotRawSignal(file_name="Mili wolt.png"),
        SampleRunGenerator(
            sub_modules=[
                MultiChannelIzhikevichModel(),
                SpikeThresholding(),
            ],
            n_samples=500,
        ),
        AggregatePerChannel(),
        ProcessSequenceItems(sub_modules=[HistogramPlotter.psth()]),
    ],
).run()
