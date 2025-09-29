import itertools
from statistics import mean, variance
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm
from auditory_model.src.modules.gammatone_filterbank import GammatoneFilterbank
from auditory_model.src.modules.hair_cells.ihc import HairCellModule
from auditory_model.src.modules.neurons.izhikevich_fast import (
    MultiChannelFastIzhikevichModel,
)
from auditory_model.src.modules.neurons.spike_detection import (
    ConstantSpikeThresholding,
)
from auditory_model.src.modules.preprocess import PreprocessLoadAudioLibrosa
from auditory_model.src.modules.utils.aggregation import (
    AggregatePerChannel,
)
from auditory_model.src.modules.utils.split_into_loop import ProcessSequenceItems
from auditory_model.src.runner import Config
import os
import pandas as pd
import numpy as np

RUN_NAME = "noise-std-mean-sweep"

os.makedirs(name=f"runs/{RUN_NAME}/", exist_ok=True)


SIGNAL_DURATION_IN_S = 1


def create_config(noise_std: float, noise_mean: float) -> Config:
    return Config(
        pure_tone_frequency=440,
        pipeline=[
            PreprocessLoadAudioLibrosa(
                take_only_first_x_ms=SIGNAL_DURATION_IN_S * 1000,
                add_empty_sound_before_in_ms=SIGNAL_DURATION_IN_S * 1000,
            ),
            GammatoneFilterbank(),
            HairCellModule(),
            MultiChannelFastIzhikevichModel(
                n_samples=50, noise_mean=noise_mean, noise_std=noise_std
            ),
            ProcessSequenceItems(
                sub_modules=[
                    ProcessSequenceItems(
                        sub_modules=[
                            ConstantSpikeThresholding(),
                        ],
                    ),
                ],
            ),
            AggregatePerChannel(),
        ],
    ).suppress_outputs()


def process_noise_std(noise_std: float, noise_mean: float):
    """Process a single noise_std value and return the results."""
    config = create_config(noise_std, noise_mean)
    output = config.run()

    max_spikes_per_second = 0
    highest_sr_rate_channel_data = None
    for channel_idx, channel_output in enumerate(output):
        evoked_sr_rates = []
        spontaneous_sr_rates = []
        for sample in channel_output:
            offset = config.sampling_rate * SIGNAL_DURATION_IN_S
            spontaneous_sr = sum(sample[:offset]) / SIGNAL_DURATION_IN_S
            evoked_sr = sum(sample[offset:]) / SIGNAL_DURATION_IN_S
            evoked_sr_rates.append(evoked_sr)
            spontaneous_sr_rates.append(spontaneous_sr)

        evoked_sr = mean(evoked_sr_rates)
        spontaneous_sr = mean(spontaneous_sr_rates)
        spontaneous_sr_var = variance(spontaneous_sr_rates)
        if evoked_sr > max_spikes_per_second:
            max_spikes_per_second = evoked_sr
            highest_sr_rate_channel_data = {
                "noise_mean": noise_mean,
                "noise_std": noise_std,  # Add noise_std to the data
                "spontaneous_sr": spontaneous_sr,
                "spontaneous_sr_var": spontaneous_sr_var,
                "evoked_sr": evoked_sr,
                "channel_idx": channel_idx,
            }

    return highest_sr_rate_channel_data


RECOMPUTE_DATA = False

if __name__ == "__main__":
    noise_std_values = [1 + (i * 0.5) for i in range(16)]
    noist_mean_values = [4.5, 5.0, 5.5, 6.0]

    if RECOMPUTE_DATA:
        # Use ProcessPoolExecutor for parallel processing
        with ProcessPoolExecutor(max_workers=2) as executor:
            # Submit all tasks and collect results with progress bar
            futures = [
                executor.submit(process_noise_std, noise_std, noise_mean)
                for noise_std, noise_mean in itertools.product(
                    noise_std_values, noist_mean_values
                )
            ]
            data = []

            for future in tqdm(as_completed(futures)):
                result = future.result()
                data.append(result)

        df = pd.DataFrame(data)
        df.to_csv(f"runs/{RUN_NAME}/data.csv", index=False)
    else:
        df = pd.read_csv(f"runs/{RUN_NAME}/data.csv")

    import matplotlib.pyplot as plt
    import seaborn as sns

    df["signal_to_noise_ratio"] = df["evoked_sr"] / df["spontaneous_sr"]
    df["signal_to_noise_ratio_db"] = 20 * np.log10(df["signal_to_noise_ratio"])
    plt.figure(figsize=(10, 6))
    sns.lineplot(x="noise_std", y="signal_to_noise_ratio_db", data=df)
    plt.savefig(f"runs/{RUN_NAME}/signal_to_noise_ratio.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.lineplot(x="noise_std", y="spontaneous_sr", data=df)
    plt.savefig(f"runs/{RUN_NAME}/spontaneous_sr.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.lineplot(x="noise_std", y="evoked_sr", data=df)
    plt.savefig(f"runs/{RUN_NAME}/evoked_sr.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    df_pivot = df[df["noise_std"] <= 16].pivot(
        index="noise_mean", columns="noise_std", values="signal_to_noise_ratio"
    )
    plot = sns.heatmap(df_pivot)
    plot.set_title("Signal to Noise Ratio Heatmap")
    plt.savefig(f"runs/{RUN_NAME}/signal_to_noise_ratio_heatmap.png")
    plt.close()
