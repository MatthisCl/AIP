from auditory_model.src.modules.neurons.izhikevich import IzhikevichModel
from auditory_model.src.modules.neurons.spike_detection import (
    SpikeThresholding,
    SpikeStatistics,
)
from auditory_model.src.modules.utils.aggregation import SelectAttributeFromDict
from auditory_model.src.modules.utils.sample_generator import SampleRunGenerator
from auditory_model.src.runner import Config
from statistics import mean, stdev
import os
import json
import pandas as pd
import seaborn as sns


def create_config(noise_mean: float, noise_std: float) -> Config:
    return Config(
        audio_file="sounds/pure_440.wav",
        run_name=f"Izhikevich Neuron model spikes histogram/{noise_mean}-{noise_std}",
        pipeline=[
            SampleRunGenerator(
                sub_modules=[
                    IzhikevichModel(noise_mean=noise_mean, noise_std=noise_std),
                    SpikeThresholding(plot_spikes_with_threshold=True),
                    SpikeStatistics(),
                    SelectAttributeFromDict(attribute_key="spikes_per_second"),
                ],
                n_samples=10,
            ),
        ],
    )


RECOMPUTE_DATA = False

BASE_DIR = "runs/neuron_noise_sweep"

os.makedirs(BASE_DIR, exist_ok=True)

if RECOMPUTE_DATA:
    sweep_noise_mean = list(-2.0 + i * (0.5) for i in range(2))
    sweep_noise_std = list(1 + (i * 1.0) for i in range(2))
    results = []

    for m in sweep_noise_mean:
        for std in sweep_noise_std:
            config = create_config(m, std)
            spikes_rates_per_second: list[float] = config.run()
            results.append(
                {
                    "noise_mean": m,
                    "noise_std": std,
                    "SR": mean(spikes_rates_per_second),
                    "SR_std": stdev(spikes_rates_per_second),
                }
            )
            with open(f"{BASE_DIR}/results.json", "w") as f:
                json.dump(results, f, indent=2)
else:
    with open(f"{BASE_DIR}/results.json", "r") as f:
        results = json.load(f)


df = pd.DataFrame.from_records(results)
df_limited = df[(df["noise_mean"] <= 15) & (df["noise_std"] <= 16)]
df = df_limited.pivot(index="noise_mean", columns=["noise_std"], values="SR")

plt = sns.heatmap(df)
# Add line at mean human SR
# Find the position in the heatmap where the value is closest to 22


HUMAN_SR = 22
for j, col_idx in enumerate(df.columns):
    closest_diff = float("inf")
    closest_pos = None
    for i, row_idx in enumerate(df.index):
        value = df.iloc[i, j]
        if not pd.isna(value):
            diff = abs(value - HUMAN_SR)
            if diff < closest_diff:
                closest_diff = diff
                closest_pos = (i + 0.5, j + 0.5)  # Center of the cell

    if closest_pos:
        plt.plot(
            closest_pos[1],
            closest_pos[0],
            marker="_",
            color="black",
            markersize=4,
            markeredgewidth=2,
        )

# Add subtitle explaining the black line
# plt.figure.suptitle(
#     f"Black line indicates values closest to {HUMAN_SR} Hz (Human value)",
#     fontsize=10,
# )


plt.set_title("Mean Spontaneous Firing Rate (Hz) with Gaussian Noise")
plt.figure.tight_layout()  # type: ignore
plt.figure.savefig(f"{BASE_DIR}/heat_map.png")  # type: ignore
