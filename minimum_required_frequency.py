from typing import Literal
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

RUN_NAME = "pure-tones-with-loudness"
df = pd.read_csv(f"runs/{RUN_NAME}/data.csv")


def plot_minimum_required_frequency(
    threshold: float = 20, mode: Literal["per_channel", "all"] = "all"
):
    # Filter for spike rates > 20
    df_thresh = df[df["spike_rate"] > threshold]

    if mode == "all":
        df_min_db = df_thresh.groupby(["frequency"])["db"].min().reset_index()
    elif mode == "per_channel":
        df_min_db = (
            df_thresh.groupby(["frequency", "channel"])["db"].min().reset_index()
        )
    else:
        raise ValueError("Unkown mode supplied")
    # Plot
    plt.figure(figsize=(10, 6))
    sns.lineplot(
        data=df_min_db,
        x="frequency",
        y="db",
        hue="channel" if mode == "per_channel" else None,
        palette="tab20",
    )

    plt.title(f"Minimum Required dB for >{threshold} Spikes/sec")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Minimum dB Level")
    plt.ylim(df["db"].min(), df["db"].max())
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"runs/{RUN_NAME}/threshold_db_plot_{mode}.png", dpi=300)
    plt.close()


plot_minimum_required_frequency(mode="all")
plot_minimum_required_frequency(mode="per_channel")
