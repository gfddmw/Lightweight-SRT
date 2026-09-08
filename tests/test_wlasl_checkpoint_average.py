from collections import OrderedDict

import pytest
import torch

from src.student_model.tools.average_wlasl_checkpoints import (
    average_state_dicts,
    extract_state_dict,
)


def test_average_state_dicts_averages_float_and_keeps_integer_reference():
    first = OrderedDict(
        weight=torch.tensor([1.0, 3.0]),
        running_mean=torch.tensor([2.0]),
        num_batches_tracked=torch.tensor(10, dtype=torch.long),
    )
    second = OrderedDict(
        weight=torch.tensor([3.0, 7.0]),
        running_mean=torch.tensor([6.0]),
        num_batches_tracked=torch.tensor(20, dtype=torch.long),
    )

    averaged = average_state_dicts([first, second], weights=[0.25, 0.75])

    assert torch.equal(averaged["weight"], torch.tensor([2.5, 6.0]))
    assert torch.equal(averaged["running_mean"], torch.tensor([5.0]))
    assert averaged["num_batches_tracked"].item() == 20


def test_average_state_dicts_rejects_incompatible_keys():
    with pytest.raises(ValueError, match="keys"):
        average_state_dicts([
            {"a": torch.tensor([1.0])},
            {"b": torch.tensor([1.0])},
        ])


def test_extract_state_dict_supports_raw_and_wrapped_checkpoints():
    state = {"weight": torch.tensor([1.0])}

    assert extract_state_dict(state) is state
    assert extract_state_dict({"model_state_dict": state}) is state
    assert extract_state_dict({"state_dict": state}) is state
