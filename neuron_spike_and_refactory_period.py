from auditory_model.src.modules.neurons.izhikevich import IzhikevichModel
from auditory_model.src.modules.neurons.spike_detection import (
    ConstantSpikeThresholding,
    SpikeStatistics,
)
from auditory_model.src.modules.plots.plot_raw_signal import PlotRawSignal
from auditory_model.src.runner import Config
import pandas as pd
import seaborn as sns

BASE_DIR = "runs/neuron_spike_and_refactory_period/"


def create_config(constant_input_current: float) -> Config:
    return Config(
        run_name="neuron_spike_and_refactory_period",
        pure_tone_frequency=440,
        pipeline=[
            IzhikevichModel(constant_input_current=constant_input_current),
            PlotRawSignal(),
            ConstantSpikeThresholding(),
            SpikeStatistics(),
        ],
    ).suppress_outputs()


data = []
for constant_input_current in [i for i in range(0, 31, 1)]:
    config = create_config(constant_input_current)
    statistics = config.run()
    data.append(statistics | {"constant_input_current": constant_input_current})


df = pd.DataFrame(data)

df.to_csv(BASE_DIR + "neuron_spike_and_refactory_period.csv", index=False)


plot = sns.lineplot(x="constant_input_current", y="spikes_per_second", data=df)
plot.set_title(f"Spike rate (Hz). Max: {df['spikes_per_second'].max()}")
plot.set_xlabel("Constant input current (mA)")
plot.set_ylabel("Spike rate (Hz)")
plot.figure.savefig(BASE_DIR + "neuron_spike_and_refactory_period.png")  # type: ignore
plot.figure.clf()

plot = sns.lineplot(x="constant_input_current", y="min_refactory_period_in_ms", data=df)
plot.set_xlabel("Constant input current (mA)")
plot.set_ylabel("Minimum refactory period (ms)")
plot.set_title(
    f"Minimum refactory period (ms). Min: {df['min_refactory_period_in_ms'].min()}"
)
plot.figure.savefig(  # type: ignore
    BASE_DIR + "neuron_spike_and_refactory_period_min_refactory_period.png"
)
