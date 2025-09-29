import pytest
from auditory_model.src.modules.utils.split_into_loop import ProcessSequenceItems
from auditory_model.src.runner import Config, RunContextHelper
from auditory_model.tests.test_modules import DoubleModule, SumCombiner


class TestProcessSequenceItems:
    @pytest.fixture
    def setup(self):
        context_helper = RunContextHelper()
        config = Config(
            audio_file="sounds/pure_440.wav",
            pipeline=[
                ProcessSequenceItems(
                    sub_modules=[DoubleModule()], combiner_module=SumCombiner()
                )
            ],
        )
        context_helper.setup(config)
        return config, context_helper

    def test_invalid_input_type(self, setup):
        config, context_helper = setup
        """Test that non-sequence input raises ValueError"""
        with pytest.raises(ValueError):
            config.pipeline[0].process(42, context_helper)

    def test_with_combiner_module(self, setup):
        """Test processing with submodules and a combiner module"""
        config, context_helper = setup
        input_data = [1, 2, 3]
        result = config.pipeline[0].process(input_data, context_helper)
        assert result == 12  # (1*2 + 2*2 + 3*2) = 12

    def test_multiple_submodules(self, setup):
        """Test processing with multiple submodules in sequence"""

        class AddOneModule:
            def process(self, input, context):
                return input + 1

        class MultiplyTwoModule:
            def process(self, input, context):
                return input * 2

        config, context_helper = setup
        config.pipeline[0].sub_modules = [AddOneModule(), MultiplyTwoModule()]
        input_data = [1, 2, 3]
        # Add: 2 + 3 + 4
        # Multiply: 4 + 6 + 8
        # Sum: 18
        result = config.pipeline[0].process(input_data, context_helper)
        assert result == 18
