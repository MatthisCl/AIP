from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from auditory_model.src.modules.neurons.izhikevich_fast import (
    MultiChannelFastIzhikevichModel,
)
import numpy as np
import pandas as pd
from auditory_model.src.modules.gammatone_filterbank import GammatoneFilterbank
from auditory_model.src.modules.hair_cells.ihc import HairCellModule
from auditory_model.src.modules.preprocess import PreprocessLoadAudioLibrosa
from auditory_model.src.modules.utils.split_into_loop import ProcessSequenceItems
from auditory_model.src.runner import Config
from auditory_model.src.modules.neurons.spike_detection import (
    ConstantSpikeThresholding,
    SpikeStatistics,
)
import os

from auditory_model.src.modules.plots.plot_raw_signal import PlotRawSignal

from auditory_model.src.modules.utils.aggregation import (
    AggregatePerChannel,
    SelectAttributeFromDict,
)
import seaborn as sns
import math
import matplotlib.pyplot as plt

RUN_NAME = "pure-tones-with-loudness-fast2"

os.makedirs(name=f"runs/{RUN_NAME}/", exist_ok=True)


def db_processing(db: float, frequency: int) -> np.ndarray:
    config = Config(
        run_name=RUN_NAME + "/" + str(frequency),
        pure_tone_frequency=frequency,
        pipeline=[
            PreprocessLoadAudioLibrosa(take_only_first_x_ms=100, db_level=db),
            PlotRawSignal(),
            GammatoneFilterbank(),
            HairCellModule(),
            MultiChannelFastIzhikevichModel(n_samples=50, noise_mean=3, noise_std=5),
            ProcessSequenceItems(
                sub_modules=[
                    ProcessSequenceItems(
                        sub_modules=[
                            ConstantSpikeThresholding(),
                            SpikeStatistics(),
                            SelectAttributeFromDict(attribute_key="spikes_per_second"),
                        ],
                    ),
                ],
            ),
            AggregatePerChannel(),
        ],
    )

    output = config.suppress_outputs().run()
    return output


f_base = 50
f_max = 20_000

steps = 40
results = []

db_min = 10
db_max = 70
db_steps = 20

RECOMPUTE_DATA = False

CSV_FILE_NAME = "data-3.csv"


def compute_spike_rate(db, f):
    return (db, f, db_processing(db, int(f)))


if __name__ == "__main__":
    if RECOMPUTE_DATA:
        with ProcessPoolExecutor() as executor:
            futures = []
            for i in range(db_steps):
                db = db_min + (i / db_steps) * (db_max - db_min)
                for j in range(0, steps):
                    f = f_base + (j / steps) * (f_max - f_base)
                    futures.append(executor.submit(compute_spike_rate, db, f))

            for t in tqdm(as_completed(futures), total=len(futures)):
                db, f, spikes_rates_channel_per_second = t.result()
                for k, channel_sr in enumerate(spikes_rates_channel_per_second):
                    rate = np.mean(channel_sr)
                    results.append(
                        {"channel": k, "spike_rate": rate, "frequency": f, "db": db}
                    )

        df = pd.DataFrame.from_records(results)

        df.to_csv(f"runs/{RUN_NAME}/{CSV_FILE_NAME}")

    df = pd.read_csv(f"runs/{RUN_NAME}/{CSV_FILE_NAME}")

    v_min = 0.0
    v_max = df["spike_rate"].max()
    # Plot individual plots
    for k in range(df["channel"].max()):
        df_k = df[df["channel"] == k].pivot(
            index="db", columns="frequency", values="spike_rate"
        )

        plot = sns.heatmap(df_k, vmin=v_min, vmax=v_max)
        plot.set_title(
            f"Mean Spontaneous Firing Rate (Hz) with Gaussian Noise for Neuron {k}"
        )
        plot.figure.tight_layout()  # type: ignore
        plot.figure.savefig(f"runs/{RUN_NAME}/heat_map-neuron-{k}.png")  # type: ignore
        plot.figure.clf()

    # Plot combined into one plot
    num_channels = df["channel"].max() + 1
    n_cols = 2
    n_rows = math.ceil(num_channels / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, n_rows * 4), dpi=300)  # type: ignore
    axes = axes.reshape(num_channels // n_cols, n_cols)

    for k_i in range(int(num_channels / n_cols)):
        for col_i in range(n_cols):
            k = k_i + col_i * int(num_channels / n_cols)  # k_i = 0 -> [0, 15]
            ax = axes[k_i, col_i]
            df_k = df[df["channel"] == k].pivot(
                index="db", columns="frequency", values="spike_rate"
            )

            sns.heatmap(df_k, vmin=v_min, vmax=v_max, ax=ax, cbar=True)
            ax.set_title(f"Neuron {k}")
            ax.invert_yaxis()  # Frequencies from low (top) to high (bottom)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Sound Level (dB)")

    # Hide any unused subplots
    for i in range(num_channels, len(axes)):
        fig.delaxes(axes[i])

    fig.tight_layout()
    os.makedirs(f"runs/{RUN_NAME}/", exist_ok=True)
    fig.savefig(f"runs/{RUN_NAME}/combined_heatmaps-2.png", dpi=300)
    plt.close(fig)  # type: ignore
