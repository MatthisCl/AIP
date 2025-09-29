"""
OHC Gain Modeling - Complete Analysis and Storage
================================================

This script performs polynomial fitting of hearing threshold data,
evaluates different polynomial degrees, and saves the best coefficients
in NumPy format for efficient storage and retrieval.

Features:
- Loads frequency-amplitude data
- Applies compression and scaling
- Fits polynomials of different degrees
- Evaluates fit quality (R²)
- Generates visualization plots
- Saves best coefficients as NumPy binary file
- Phon value lookup from frequency and amplitude
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from pathlib import Path
from typing import Dict, Literal
from scipy.interpolate import griddata
from scipy.interpolate import RBFInterpolator
import json

zAxisValue = Literal["Phon", "Scaling Factor"]


class OHCGainFunctionFitting:
    """
    Complete OHC (Outer Hair Cell) gain modeling pipeline.
    """

    def __init__(self, output_folder: str = "ohc_gain_fitting", all_phons: list[int] = [0, 30, 60, 90]):
        """
        Initialize the OHC gain function fitting system.

        Args:
            output_folder (str): Directory for output files
        """
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(parents=True, exist_ok=True)

        # Extract frequencies and amplitudes
        self.all_frequencies = []
        self.all_amplitudes = []
        self.all_scaling_factors = []
        self.all_phons = all_phons

        self.phon_amplitudes = None

        # Phon lookup data
        self._lookup_data = None

    def load_amplitudes(self) -> Dict[int, np.ndarray]:
        """Load all amplitudes.npy files and return them as dict."""
        amplitudes_data = {}
        for phon in self.all_phons:
            # Load amplitude data
            amp_file = os.path.join(self.output_folder, f"amplitudes_phon_{phon}.npy")
            if os.path.exists(amp_file):
                amplitudes_data[phon] = np.load(amp_file)
                print(f"✓ Loaded {phon} phon data: {amplitudes_data[phon].shape}")
            else:
                print(f"⚠ Warning: {amp_file} not found")

        # [phon, (frequency, amplitude)]
        self.phon_amplitudes = amplitudes_data

        for phon, amplitude_data in self.phon_amplitudes.items():
            # Assuming amplitude_data is 2D array: [frequency, amplitude]
            frequencies = amplitude_data[:, 0]
            amplitudes = amplitude_data[:, 1]
            self.all_frequencies.append(np.array(frequencies))
            self.all_amplitudes.append(np.array(amplitudes))

    def _prepare_lookup_data(self):
        """Prepare data for phon value lookup."""
        frequency_amplitude_pairs = []
        phon_values = []
        scaling_array = []

        for phon, items in self.phon_amplitudes.items():
            frequency_amplitude_pairs.extend(items)  # each item is (freq, amp)
            phon_values.extend([phon] * len(items))

            # Calculate sone value
            if phon >= 40:
                sone = 2 ** ((phon - 40) / 10)
            else:
                sone = max(0.00000001, (phon / 40) ** 2.86 - 0.005)  # Avoid negative values

            # Assuming amplitude_data is 2D array: [frequency, amplitude]
            amplitudes = items[:, 1]

            # Calculate scaling array
            # We expect the amplitude to be ~1 for 0 phon and
            # increase according to sone value
            # scaling_factor = target_amplitude / current_amplitude
            target_amplitude = 1 + (1 * sone)
            scaling_array.extend(
                target_amplitude / (amplitudes + 1e-10)
            )  # Avoid division by zero

        self._lookup_data = {
            "x_log_frequency_amplitude": np.log10(
                np.array(frequency_amplitude_pairs) + +1e-8
            ),
            "y_phon": np.array(phon_values),
            # TODO: Think about only use log scale for phon values >40
            "y_log_scaling_factor": np.log10(np.array(scaling_array) + 1e-8),
        }

    def save_interpolator_data(self):
        filepath_prefix = str(self.output_folder / "interpolator")

        if self._lookup_data is None:
            raise ValueError(
                "Lookup data not prepared. Run calculate_scaling_arrays() first."
            )

        points = self._lookup_data["x_log_frequency_amplitude"]  # shape: (N, 2)
        values = self._lookup_data["y_log_scaling_factor"]  # shape: (N,)

        np.save(filepath_prefix + "_points.npy", points)
        np.save(filepath_prefix + "_values.npy", values)
        with open(filepath_prefix + "_params.json", "w") as f:
            json.dump({"kernel": "linear"}, f)

    def load_interpolator_data(self):
        filepath_prefix = str(self.output_folder / "interpolator")

        points = np.load(filepath_prefix + "_points.npy")
        values = np.load(filepath_prefix + "_values.npy")
        with open(filepath_prefix + "_params.json", "r") as f:
            params = json.load(f)
        interpolator = RBFInterpolator(points, values, kernel=params["kernel"])
        return interpolator

    def get_phon_value(self, frequency: float, amplitude: float) -> float:
        """
        Get phon value for given frequency and amplitude using RBF interpolation in log log space.

        Args:
            frequency: Frequency in Hz
            amplitude: Amplitude (output of Gammatonefilterbank)

        Returns:
            Interpolated (or extrapolated) phon value
        """
        if self._lookup_data is None:
            raise ValueError(
                "Lookup data not prepared. Run calculate_scaling_arrays() first."
            )

        points = self._lookup_data["x_log_frequency_amplitude"]  # shape: (N, 2)
        values = self._lookup_data["y_phon"]  # shape: (N,)

        target_point = np.array([[np.log10(frequency), np.log10(amplitude)]])

        interpolator = RBFInterpolator(points, values, kernel="linear")

        interpolated_phon = interpolator(target_point)[0]

        return float(interpolated_phon)

    def get_phon_scaling_coefficient(self, frequency: float, amplitude: float) -> float:
        """
        Get phon value for given frequency and amplitude using RBF interpolation in log log space.

        Args:
            frequency: Frequency in Hz
            amplitude: Amplitude (output of Gammatonefilterbank)

        Returns:
            Interpolated (or extrapolated) scaling coefficient value
        """
        if self._lookup_data is None:
            raise ValueError(
                "Lookup data not prepared. Run calculate_scaling_arrays() first."
            )

        points = self._lookup_data["x_log_frequency_amplitude"]  # shape: (N, 2)
        values = self._lookup_data["y_log_scaling_factor"]  # shape: (N,)

        target_point = np.array([[np.log10(frequency), np.log10(amplitude)]])

        interpolator = RBFInterpolator(points, values, kernel="linear")

        # Interpolate/extrapolate the value
        interpolated_phon = interpolator(target_point)[0]

        # Scale value back from log range
        return float(10**interpolated_phon)

    def plot_phon_surface_multi_view(
        self, zAxis: zAxisValue = "Phon", save_plot: bool = True
    ):
        """
        Plot the same 3D surface from multiple angles in one figure with fixed-size subplots.
        """
        if self._lookup_data is None:
            raise ValueError(
                "Lookup data not prepared. Run calculate_scaling_arrays() first."
            )

        # Extract and log-transform frequency and amplitude
        points = self._lookup_data["x_log_frequency_amplitude"]
        if zAxis == "Phon":
            values = self._lookup_data["y_phon"]
        elif zAxis == "Scaling Factor":
            values = self._lookup_data["y_log_scaling_factor"]
        else:
            raise ValueError("Provided zAxis value not known.")

        frequencies = points[:, 0]
        amplitudes = points[:, 1]

        freq_range = np.linspace(np.min(frequencies), np.max(frequencies), 100)
        amp_range = np.linspace(np.min(amplitudes), np.max(amplitudes), 100)
        freq_grid, amp_grid = np.meshgrid(freq_range, amp_range)

        phon_grid = griddata(
            np.column_stack([frequencies, amplitudes]),
            values,
            np.column_stack([freq_grid.ravel(), amp_grid.ravel()]),
            method="linear",
            fill_value=np.nan,
        ).reshape(freq_grid.shape)

        fig = plt.figure(figsize=(16, 8))
        gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.15)

        # Different viewing angles
        view_angles = [
            (70, 80),
            (200, 10),
        ]

        for i, (azim, elev) in enumerate(view_angles):
            ax = fig.add_subplot(gs[0, i], projection="3d")

            surf = ax.plot_surface(
                freq_grid,
                amp_grid,
                phon_grid,
                cmap="viridis",
                alpha=0.8,
                linewidth=0,
                antialiased=True,
            )

            ax.scatter(frequencies, amplitudes, values, c="red", s=20)

            # Set log ticks but display linear labels
            x_ticks = ax.get_xticks()
            y_ticks = ax.get_yticks()
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(
                [f"{10**x:.0f}" if i % 2 == 0 else "" for i, x in enumerate(x_ticks)]
            )
            ax.set_yticks(y_ticks)
            ax.set_yticklabels(
                [f"{10**y:.2f}" if i % 2 == 0 else "" for i, y in enumerate(y_ticks)]
            )

            ax.set_xlabel("Frequency in Hz")
            ax.set_ylabel("Amplitude")
            if elev > 60:
                ax.set_zlabel("")
                ax.set_zticks([])
                ax.tick_params(axis="z", which="both", length=0)
            else:
                ax.set_zlabel(zAxis)
            ax.set_title(f"View: azim={azim}°, elev={elev}°")
            ax.view_init(elev=elev, azim=azim)

        # Colorbar in its own fixed-sized axis
        cax = fig.add_subplot(gs[0, 2])
        fig.colorbar(surf, cax=cax)

        fig.suptitle(f"{zAxis} Value Lookup Surface - Multiple Views", fontsize=14)

        if save_plot:
            plot_path = self.output_folder / f"{zAxis}_lookup_surface_multi_view.png"
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            print(f"✓ Multi-view plot saved: {plot_path}")

        plt.close()

    def create_interpolator_from_data(self, plot_phon_surface: bool = True) -> None:
        """Create Interpolator based on amplitude data for different phon levels (iso226 standard)."""
        print("=" * 50)

        # Step 1: Load amplitude data
        self.load_amplitudes()

        # Step 2: Prepare data
        self._prepare_lookup_data()

        # Step 3: Save interpolator data
        self.save_interpolator_data()

        # Step 4: Create phon lookup surface plot (optional)
        if plot_phon_surface:
            self.plot_phon_surface_multi_view(zAxis="Phon", save_plot=True)
            self.plot_phon_surface_multi_view(zAxis="Scaling Factor", save_plot=True)


def main():
    """
    Main function to create interpolator and plots.
    """
    folder = "ohc_gain_fitting"
    ohc_model = OHCGainFunctionFitting(output_folder=folder, all_phons=[i for i in range(0, 91, 10)])
    results = ohc_model.create_interpolator_from_data(plot_phon_surface=True)

    print("\n" + "=" * 40)
    print("PHON LOOKUP EXAMPLES")
    print("=" * 40)

    test_cases_phon = [
        (977, 0.0003, "0"),
        (977, 0.0081, "30"),
        (977, 0.2631, "60"),
        (977, 8.5968, "90"),
        (82, 0.5360, "30"),
        (82, 3.50, "between 30-60"),
        (82, 5.9765, "60"),
        (400, 0.5360, "between 30-60"),
        (82, 70.00, "over 90"),
    ]

    for freq, amp, expected in test_cases_phon:
        phon_value = ohc_model.get_phon_value(freq, amp)
        print(
            f"Frequency: {freq:4d} Hz, Amplitude: {amp} → Phon: {phon_value:.2f}. Expected {expected}"
        )

    return results


if __name__ == "__main__":
    results = main()
