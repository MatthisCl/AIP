from typing import Literal, TYPE_CHECKING
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

from auditory_model.src.utils.filter import apply_butterworth_filter
from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.utils.helpers import center_frequencies_glasberg

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper

# Values from Verhulstetal2018
# https://github.com/HearingTechnology/Verhulstetal2018Model/blob/master/inner_hair_cell2018.py
RESTING_POTENTIAL: float = -0.05703  # ≈ –57.03 mV : resting_potential at equilibrium
PEAK_POTENTIAL: float = (
    -0.04
)  # ≈ –40 mV : peak resting potential at 100 dB 4 kHz (where nerve fibers saturate)


class MembranePotentialModule(AuditoryModule):
    """
    Qutoe from Auditory Neuroscience: Making Sense of Sound
    (Jan Schnupp, Israel Nelken, and Andrew King) page 67.

    The cell membrane acts much like a small capacitor, which needs to be discharged
    every time a deflection of the hair cell bundle is to be reflected in the membrane
    voltage. This discharging, and subsequent recharging, of the cell membrane's capacitance
    takes time. When the stimulation frequency increases from a few hundred to a few
    thousand hertz, therefore, the hair cell gradually changes from an AC (alternating current) mode,
    where every cycle is represented, to a DC (direct current) mode, in which there is a
    continuous depolarization, whose magnitude reflects the amplitude of the stimulus.
    The DC mode comes about through a slight asymmetry in the effects of displacing the
    stereocilia. Opening the channels can depolarize a hair cell more than closing the
    channels hyperpolarizes it. This is simply because only a small proportion are open
    at rest. The loss of AC at high frequencies has important consequences for the amount
    of detail that the ear can capture about the temporal fine structure of a sound.

    Models the electrical behavior of IHC membrane with:
    - AC component: Fast oscillations following stimulus frequency
    - DC component: Slow envelope response
    - Intensity-dependent AC/DC weighting
    """

    gain_max: float = 2.0
    # Accuarate measurement 38.317179800267525
    max_amplitude: int = 38.3
    """Max amplitude measured for 4kHz 100db SPL. Where fireing usually saturates. ()"""
    use_membrane_potential_simple: bool = True
    """Boolean which choose which membrane potential method should be used."""
    plot_channel: int = 7
    plot_time_window: float = 0.01

    module_name: Literal["ihc_membrane_potential"] = "ihc_membrane_potential"
    output_path: str

    # AC/DC Parameters
    TAU_AC: float = 0.002  # 0.1ms - Very fast for AC component (follows stimulus)
    TAU_DC: float = 0.015  # 2ms - Slower for DC component (envelope)
    SATURATION_FACTOR: float = 0.1  # Controls membrane saturation steepness
    DC_SHIFT_FACTOR: float = 0.01  # Small asymmetry factor

    # def apply_ac_dc_filtering_after_saturation(
    #     self,
    #     saturated_signal: np.ndarray,
    #     context_helper: "RunContextHelper",
    # ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    #     """
    #     Apply AC/DC decomposition to saturated signal.
    #     This models different membrane time constants acting on the already-saturated input.

    #     Parameters:
    #         saturated_signal: Saturated signal [channels, time]
    #         fs: Sampling frequency

    #     Returns:
    #         tuple: (combined_signal, ac_component, dc_component)
    #     """
    #     fs = context_helper.sampling_rate
    #     dt = 1 / fs

    #     # AC component: Fast time constant (follows stimulus oscillations)
    #     # Time window is small, rapid changes are filtered less (moderate lowpass filtering)
    #     alpha_ac = dt / (self.TAU_AC + dt)
    #     b_ac = [alpha_ac]
    #     a_ac = [1, -(1 - alpha_ac)]

    #     # DC component: Slow time constant (envelope tracking)
    #     # Time window is much larger, rapid changes in input sigal
    #     # get filtered (strong lowpass filtering)
    #     alpha_dc = dt / (self.TAU_DC + dt)
    #     b_dc = [alpha_dc]
    #     a_dc = [1, -(1 - alpha_dc)]

    #     # Mathematical formula for lowpassfiltering
    #     # y[n] = b * x[n] + -a[1] * y[n−1]
    #     # e.g. 0.38 * x[n] + 0.62 * y[n-1] for samplefrequency 16000 and time window 0.0001

    #     # Apply filtering to each channel of the saturated signal
    #     ac_component = np.vstack([lfilter(b_ac, a_ac, ch) for ch in saturated_signal])
    #     dc_component = np.vstack([lfilter(b_dc, a_dc, ch) for ch in saturated_signal])

    #     # ac_component = saturated_signal - dc_component
    #     # Frequency-weighting
    #     # Get center frequencies and convert it to scaling factors per channel (shape: (n_channels, 1))
    #     center_freqs = center_frequencies_glasberg(
    #         context_helper.f_max, context_helper.f_min, context_helper.num_channels
    #     )
    #     freq_normalized = np.clip(center_freqs / np.max(center_freqs), 0, 1)[
    #         :, np.newaxis
    #     ]

    #     # Adaptive weights: high frequencies favors DC
    #     ac_weight = 0.8 - 0.6 * freq_normalized
    #     dc_weight = 0.2 + 0.6 * freq_normalized

    #     combined = ac_weight * ac_component + dc_weight * dc_component

    #     return combined, ac_component, dc_component

    def apply_ac_dc_filtering_simple(
        self,
        saturated_signal: np.ndarray,
        context_helper: "RunContextHelper",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply simple DC/AC filtering using a lowpass Butterworth filter at 1 kHz.

        Parameters:
            saturated_signal: Saturated signal [channels, time]
            context_helper: Context helper with sampling rate and frequency info

        Returns:
            tuple: (combined_signal, ac_component, dc_component)
        """
        # 1kHz cutoff mentioned in
        # https://ieeexplore.ieee.org/document/1329157
        # Apply a lowpass filter to extract DC component (envelope)
        dc_component = apply_butterworth_filter(
            saturated_signal,
            context_helper.sampling_rate,
            order=2,
            btype="lowpass",
            cutoff=1000
        )

        # AC component = signal - DC component
        ac_component = saturated_signal - dc_component

        # Just use dc
        combined = 1 * dc_component + 0 * ac_component

        return combined, ac_component, dc_component


    def apply_ac_dc_filtering(
        self,
        saturated_signal: np.ndarray,
        context_helper: "RunContextHelper",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply AC/DC decomposition to saturated signal.
        This models different membrane time constants acting on the already-saturated input.

        Parameters:
            saturated_signal: Saturated signal [channels, time]
            context_helper: Context helper with sampling rate and frequency info

        Returns:
            tuple: (combined_signal, ac_component, dc_component)
        """
        fs = context_helper.sampling_rate
        dt = 1 / fs

        # DC component: Slow time constant (envelope tracking)
        alpha_dc = dt / (self.TAU_DC + dt)
        b_dc = [alpha_dc]
        a_dc = [1, -(1 - alpha_dc)]
        dc_component = np.vstack([lfilter(b_dc, a_dc, ch) for ch in saturated_signal])

        # Membrane potential: Intermediate filtering of the saturated signal
        alpha_mem = dt / (self.TAU_AC + dt)
        b_mem = [alpha_mem]
        a_mem = [1, -(1 - alpha_mem)]
        membrane_potential = np.vstack([lfilter(b_mem, a_mem, ch) for ch in saturated_signal])

        # AC component: Oscillatory part = membrane potential minus DC envelope
        ac_component = membrane_potential - dc_component

        # Frequency-dependent attenuation of the AC component (membrane acts as lowpass)
        center_freqs = center_frequencies_glasberg(
            context_helper.f_max, context_helper.f_min, context_helper.num_channels
        )
        freq_normalized = center_freqs / np.max(center_freqs)
        ac_attenuation = np.exp(-freq_normalized * 3)  # Exponential decay

        ac_component *= ac_attenuation[:, np.newaxis]

        # Combine AC and DC with frequency-dependent weighting
        ac_weight = ac_attenuation[:, np.newaxis]
        dc_weight = 1 - ac_weight * 0.8  # Favor DC at high frequencies

        combined = ac_weight * ac_component + dc_weight * dc_component

        return combined, ac_component, dc_component

    
    def apply_membrane_saturation(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply physiological membrane saturation.
        Converts linear [0, self.max_amplitude] input to nonlinear [0, self.max_amplitude] output that saturates at high levels.

        Parameters:
            signal: Amplified signal [0, self.max_amplitude]

        Returns:
            saturated: Nonlinearly saturated signal [0, self.max_amplitude]
        """
        # Exponential saturation: fast rise, then plateau
        # Higher SATURATION_FACTOR = steeper saturation curve
        s = 1 - np.exp(-self.SATURATION_FACTOR * signal)
        s_max = 1 - np.exp(-self.SATURATION_FACTOR * self.max_amplitude)
        return (s / s_max) * self.max_amplitude

    def calculate_membrane_potential(self, saturated_signal: np.ndarray) -> np.ndarray:
        """
        Convert saturated signal [0, self.max_amplitude] to membrane potential using Verhulst parameters.

        Parameters:
            saturated_signal: Saturated signal between 0 and self.max_amplitude

        Returns:
            membrane_potential: Potential in volts
        """
        normalized_signal = saturated_signal / self.max_amplitude
        potential = (
            RESTING_POTENTIAL + (PEAK_POTENTIAL - RESTING_POTENTIAL) * normalized_signal
        )

        return potential

    # def add_dc_asymmetry(self, membrane_potential: np.ndarray) -> np.ndarray:
    #     """
    #     Adds a small DC shift to model biological asymmetry.
    #     Only applied to positive deviations from resting potential.

    #     Parameters:
    #         membrane_potential: Membrane potential [channels, time]

    #     Returns:
    #         V_dc: Membrane potential with added DC offset
    #     """
    #     # Only shift positive deviations from resting potential
    #     positive_deviation = np.maximum(0, membrane_potential - self.RESTING_POTENTIAL)
    #     dc_offset = self.DC_SHIFT_FACTOR * positive_deviation

    #     return membrane_potential + dc_offset

    def _plot_ac_dc_components(
        self,
        membrane_potential: np.ndarray,
        ac_component: np.ndarray,
        dc_component: np.ndarray,
        channel: int,
        context_helper: "RunContextHelper",
    ):
        """Plot AC/DC components and final membrane potential."""
        time_axis = (
            np.arange(membrane_potential.shape[1]) / context_helper.sampling_rate
        )
        time_window = self.plot_time_window
        num_samples = int(time_window * context_helper.sampling_rate)

        plt.figure(figsize=(15, 10))

        # AC Component
        plt.subplot(3, 1, 1)
        plt.plot(
            time_axis[:num_samples],
            ac_component[channel, :num_samples] * 1000,  # convert to mV
            label="AC Component",
            linewidth=1.5,
            color="blue",
        )
        plt.ylabel("Potential (mV)")
        plt.title("AC Component (Fast Oscillations)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # DC Component
        plt.subplot(3, 1, 2)
        plt.plot(
            time_axis[:],
            dc_component[channel, :],
            label="DC Component",
            linewidth=2,
            color="red",
        )
        plt.ylabel("Potential (mV)")
        plt.title("DC Component (Envelope)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Combined Membrane Potential
        plt.subplot(3, 1, 3)
        plt.plot(
            time_axis[:],
            membrane_potential[channel, :],
            label="Membrane Potential",
            linewidth=1.5,
            color="black",
        )
        plt.xlabel("Time (ms)")
        plt.ylabel("Potential")
        plt.title("Combined IHC Membrane Potential")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()

    def _plot_ac_dc_components_raw(
        self,
        membrane_potential: np.ndarray,
        ac_component: np.ndarray,
        dc_component: np.ndarray,
        channel: int,
        context_helper: "RunContextHelper",
    ):
        """Plot AC/DC components and final membrane potential."""
        time_axis = (
            np.arange(membrane_potential.shape[1]) / context_helper.sampling_rate
        )
        time_window = self.plot_time_window
        num_samples = int(time_window * context_helper.sampling_rate)

        plt.figure(figsize=(15, 10))

        # AC Component
        plt.subplot(3, 1, 1)
        plt.plot(
            time_axis[:num_samples],
            ac_component[channel, :num_samples],
            label="AC Component",
            linewidth=1.5,
            color="blue",
        )
        plt.ylabel("Potential")
        plt.title("AC Component (Fast Oscillations)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # DC Component
        plt.subplot(3, 1, 2)
        plt.plot(
            time_axis[:],
            dc_component[channel, :],
            label="DC Component",
            linewidth=2,
            color="red",
        )
        plt.ylabel("Potential")
        plt.title("DC Component (Envelope)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Combined Membrane Potential
        plt.subplot(3, 1, 3)
        plt.plot(
            time_axis[:],
            membrane_potential[channel, :],
            label="Membrane Potential",
            linewidth=1.5,
            color="black",
        )
        plt.xlabel("Time (ms)")
        plt.ylabel("Potential (mV)")
        plt.title("Combined IHC Membrane Potential")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()

    def _plot_saturation(
        self,
        signal: np.ndarray,
        saturated: np.ndarray,
        channel,
        context_helper: "RunContextHelper",
    ):
        time_axis = np.arange(signal.shape[1]) / context_helper.sampling_rate
        time_window = self.plot_time_window / 10
        num_samples = int(time_window * context_helper.sampling_rate)

        plt.figure(figsize=(12, 8))
        plt.subplot(2, 1, 1)
        plt.plot(
            time_axis[:num_samples],
            signal[channel, :num_samples],
            label="Original Signal",
            linewidth=2,
        )
        plt.ylim(0, np.max(signal[self.plot_channel, :num_samples]))
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title("Original Signal")
        plt.legend()
        plt.grid(True)

        plt.subplot(2, 1, 2)
        plt.plot(
            time_axis[:num_samples],
            saturated[channel, :num_samples],
            label="Saturated Signal",
            linewidth=2,
            color="orange",
        )
        plt.ylim(0, np.max(saturated[self.plot_channel, :num_samples]))
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title("Saturation adapted Signal")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path("saturation_" + self.output_path))
        plt.close()

    def process(
        self, input: np.ndarray, context_helper: "RunContextHelper"
    ) -> np.ndarray:
        """
        Process input through IHC membrane potential model.

        Physiological order:
        1. Saturation (membrane response to stimulus)
        2. AC/DC filtering (different membrane time constants)
        3. Membrane potential calculation

        Parameters:
            input: Rectified input signal [channels, time] - normalized [0,1]
            context_helper: Runtime context

        Returns:
            membrane_potential: IHC membrane potential [channels, time]
        """
        print("max before saturation", np.max(input))
        # Step 1: Apply physiological membrane saturation
        saturated = self.apply_membrane_saturation(input)
        
        if context_helper.should_save_plots():
            self._plot_saturation(input, saturated, self.plot_channel, context_helper)

        # Step 2: Apply AC/DC filtering to saturated signal (parallel membrane time constants)
        if self.use_membrane_potential_simple:
            combined_filtered, ac_component, dc_component = (
                self.apply_ac_dc_filtering_simple(saturated, context_helper)
            )
        # Is not working yet
        else:
            combined_filtered, ac_component, dc_component = self.apply_ac_dc_filtering(
                saturated, context_helper
            )

        # # Step 4: Add small biological asymmetry
        # membrane_potential_final = self.add_dc_asymmetry(membrane_potential)

        # Plot results (show AC/DC components from saturated signal)
        # self._plot_ac_dc_components(
        #     membrane_potential_final,
        #     ac_component,
        #     dc_component,
        #     self.plot_channel,
        #     context_helper,
        # )
        
        if context_helper.should_save_plots():
            # # Step 3: Map to correct value range for plotting
            membrane_potential = self.calculate_membrane_potential(combined_filtered)
            ac_component = self.calculate_membrane_potential(ac_component)
            dc_component = self.calculate_membrane_potential(dc_component)
            self._plot_ac_dc_components_raw(
                membrane_potential,
                ac_component,
                dc_component,
                self.plot_channel,
                context_helper,
            )

        return combined_filtered
