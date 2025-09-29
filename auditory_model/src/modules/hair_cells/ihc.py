from typing import Literal, TYPE_CHECKING
import numpy as np
import matplotlib.pyplot as plt
from pydantic import PrivateAttr

from auditory_model.src.modules.base import AuditoryModule
from auditory_model.src.modules.hair_cells.ohc import GainModelType

from auditory_model.src.modules.hair_cells import (
    RectificationModule,
    TemporalAdaptionModule,
    MembranePotentialModule,
    OHCModule,
)

from auditory_model.src.modules.hair_cells.rectification import RectificationMode

if TYPE_CHECKING:
    from auditory_model.src.runner import RunContextHelper


class HairCellModule(AuditoryModule):
    """
    Composite module simulating complete inner hair cell processing.

    Combines rectification, temporal adaptation, and electrical processing
    in a single module representing the full IHC signal transformation chain.
    """

    module_name: Literal["hair_cell_model"] = "hair_cell_model"
    _ohc: OHCModule = PrivateAttr()
    _rectification: RectificationModule = PrivateAttr()
    _temporal_adaptation: TemporalAdaptionModule = PrivateAttr()
    _membrane_potential: MembranePotentialModule = PrivateAttr()

    plot_channel: int = 7
    plot_channels: list[int] = [1, 7, 8]
    plot_time_window: float = 0.04
    output_path: str = "inner_hair_cell_complete.png"
    ohc_gain_function_path: str = "ohc_gain_fitting/polynomial_coefficients.npy"

    # Rectification
    rectification_mode: RectificationMode = "max"
    rectification_sharpness: float = 5.0

    # OHC Amplification
    ohc_gain_mode: GainModelType = "fitted_iso226"
    ohc_gain_max: float = 2.0
    ohc_compression_rate: float = 0.3
    ohc_noise_threshold: float = 0.1

    # Membrane Potential
    use_membrane_potential_simple: bool = True

    max_current_izhikevich: float = 30.0  # mA
    steepness_izhikevich: float = 0.5  # steepness of sigmoid transformation

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Sub-modules für die verschiedenen IHC-Verarbeitungsschritte
        self._rectification = RectificationModule(
            output_path="rectification.png",
            plot_channel=self.plot_channel,
            plot_time_window=self.plot_time_window,
            mode=self.rectification_mode,
            sharpness=self.rectification_sharpness,
        )

        # self._temporal_adaptation = TemporalAdaptionModule(
        #     output_path="temporal_adaption.png",
        #     plot_channel=self.plot_channel,
        # )

        self._membrane_potential = MembranePotentialModule(
            output_path="membrane_potential.png",
            plot_channel=self.plot_channel,
            plot_time_window=self.plot_time_window * 10,
            gain_max=self.ohc_gain_max,
            use_membrane_potential_simple=self.use_membrane_potential_simple,
        )

        self._ohc = OHCModule(
            gain_model=self.ohc_gain_mode,
            gain_max=self.ohc_gain_max,
            gain_function_path=self.ohc_gain_function_path,
            compression_rate=self.ohc_compression_rate,
            noise_threshold=self.ohc_noise_threshold,
            output_path="ohc.png",
            plot_channel=self.plot_channel,
            plot_channels=self.plot_channels,
            plot_time_window=self.plot_time_window,
        )

    def _transform_for_izhikevich(self, ihc_response: np.ndarray) -> np.ndarray:
        """
        Transform value range to Izhikevich-compatible input current.
        A sigmoid function is used to simulate more realistic neuronal input behavior.

        Parameters:
            ihc_response: IHC response (n_channels, size); value range [0,1]

        Returns:
            Transformed signal suitable for Izhikevich model
        """
        midpoint = 10

        # Sigmoid-like transformation
        x = -self.steepness_izhikevich * (ihc_response - midpoint)
        sigmoid = 1 / (1 + np.exp(x))

        # Scale to maximum input current
        input_current = sigmoid * self.max_current_izhikevich
        return input_current

    def _plot_izhikevich_transform(
        self,
        izhikevich_input: np.ndarray,
        context_helper: "RunContextHelper",
    ):
        time_axis = np.arange(izhikevich_input.shape[1]) / context_helper.sampling_rate

        colors = plt.cm.tab10(np.linspace(0, 1, len(self.plot_channels)))

        plt.figure(figsize=(12, 8))
        max_val = 0
        for i, channel in enumerate(self.plot_channels):
            plt.plot(
                time_axis,
                izhikevich_input[channel, :],
                label=f"Channel {channel}",
                linewidth=2,
                color=colors[i],
            )
            max_val = max(max_val, np.max(izhikevich_input[channel, :]))

        plt.ylim(0, max_val)
        plt.xlabel("Time (s)")
        plt.ylabel("izhikevich Current (mA)")
        plt.title("Izhikevich model input")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(context_helper.get_base_file_path(self.output_path))
        plt.close()

    def process(
        self, input: np.ndarray, context_helper: "RunContextHelper"
    ) -> np.ndarray:
        """Process through all IHC sub-modules sequentially."""

        context_helper.log("Processing through Inner Hair Cell Module...")

        # Rectification
        rectified = self._rectification.process(input, context_helper)

        # Outer Hair Cell aplification
        amplified = self._ohc.process(rectified, context_helper)

        # Membrane Potential
        ihc_potential = self._membrane_potential.process(amplified, context_helper)

        # Probably already done in neuron model
        # Temporal Adaption
        # adapted = self._temporal_adaptation.process(ihc_potential, context_helper)

        izhikevich_current = self._transform_for_izhikevich(ihc_potential)

        self._plot_izhikevich_transform(izhikevich_current, context_helper)
        return izhikevich_current
