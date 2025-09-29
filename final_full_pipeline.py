from auditory_model.src.modules.gammatone_filterbank import GammatoneFilterbank
from auditory_model.src.modules.neurons.izhikevich import MultiChannelIzhikevichModel
from auditory_model.src.modules.neurons.spike_detection import ConstantSpikeThresholding
from auditory_model.src.modules.plots.multi_psth import MultiHistogramPlotter
from auditory_model.src.modules.plots.plot_raw_signal import PlotRawSignal
from auditory_model.src.modules.preprocess import PreprocessLoadAudioLibrosa
from auditory_model.src.modules.utils.aggregation import AggregatePerChannel
from auditory_model.src.modules.utils.caching_module import OutputCachingModule
from auditory_model.src.modules.utils.sample_generator import SampleRunGenerator
from auditory_model.src.runner import Config
from auditory_model.src.modules.hair_cells import HairCellModule


plot_channels = [0, 5, 12, 30]
plot_channel = 5
plot_time_window = (1 / 440) * 10  # 10 ms for a 440 Hz tone

Config(
    audio_file="sounds/kuckuck.wav",
    run_name="präsi-kuckuck",
    pipeline=[
        OutputCachingModule(
            sub_modules=[
                PreprocessLoadAudioLibrosa(
                    add_empty_sound_before_in_ms=200,
                    add_empty_sound_after_in_ms=100,
                    use_db_spl_scaling=True,
                    db_level=80,
                ),
                PlotRawSignal(file_name="preprocessed_signal.png"),
                GammatoneFilterbank(
                    output_path="basilar_membrane.png",
                    plot_channels=plot_channels,
                    plot_time_window=plot_time_window,
                ),
                HairCellModule(
                    plot_channel=plot_channel,
                    plot_channels=plot_channels,
                    plot_time_window=plot_time_window,
                    output_path="izhikevich_transformation.png",
                ),
                PlotRawSignal(file_name="Mili wolt.png"),
                SampleRunGenerator(
                    sub_modules=[
                        MultiChannelIzhikevichModel(
                            plot_channels=plot_channels,
                        ),
                        ConstantSpikeThresholding(),
                    ],
                    n_samples=50,
                ),
                AggregatePerChannel(),
            ]
        ),
        # ProcessSequenceItems(sub_modules=[HistogramPlotter.psth()]),
        MultiHistogramPlotter.multi_psth(plot_channels=plot_channels),
    ],
).run()
