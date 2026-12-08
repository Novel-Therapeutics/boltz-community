from types import SimpleNamespace

import torch

from boltz.model.modules.confidence import (
    _concat_confidence_outputs as concat_confidence_v1,
)
from boltz.model.modules.confidencev2 import ConfidenceModule
from boltz.model.modules.confidencev2 import (
    _concat_confidence_outputs as concat_confidence_v2,
)


def _sample_outputs():
    return [
        {
            "ptm": torch.tensor([1.0]),
            "chains_pae": {
                0: torch.tensor([2.0]),
            },
            "pair_chains_pae": {
                0: {
                    0: torch.tensor([3.0]),
                    1: torch.tensor([4.0]),
                }
            },
            "pair_chains_iptm": {
                0: {
                    0: torch.tensor([5.0]),
                }
            },
        },
        {
            "ptm": torch.tensor([10.0]),
            "chains_pae": {
                0: torch.tensor([20.0]),
            },
            "pair_chains_pae": {
                0: {
                    0: torch.tensor([30.0]),
                    1: torch.tensor([40.0]),
                }
            },
            "pair_chains_iptm": {
                0: {
                    0: torch.tensor([50.0]),
                }
            },
        },
    ]


def test_concat_confidence_outputs_v1_handles_nested_dicts():
    result = concat_confidence_v1(_sample_outputs())

    assert torch.equal(result["ptm"], torch.tensor([1.0, 10.0]))
    assert torch.equal(result["chains_pae"][0], torch.tensor([2.0, 20.0]))
    assert torch.equal(
        result["pair_chains_pae"][0][1], torch.tensor([4.0, 40.0])
    )
    assert torch.equal(
        result["pair_chains_iptm"][0][0], torch.tensor([5.0, 50.0])
    )


def test_concat_confidence_outputs_v2_handles_nested_dicts():
    result = concat_confidence_v2(_sample_outputs())

    assert torch.equal(result["ptm"], torch.tensor([1.0, 10.0]))
    assert torch.equal(result["chains_pae"][0], torch.tensor([2.0, 20.0]))
    assert torch.equal(
        result["pair_chains_pae"][0][1], torch.tensor([4.0, 40.0])
    )
    assert torch.equal(
        result["pair_chains_iptm"][0][0], torch.tensor([5.0, 50.0])
    )


def test_sequential_confidence_keeps_each_record_with_its_samples():
    batch_size, multiplicity = 2, 3
    pass_sizes = []

    def one_sample_of_every_record(
        s_inputs, s, z, x_pred, feats, pred_distogram_logits, **kwargs
    ):
        pass_sizes.append(x_pred.shape[0])
        return {
            "ptm": x_pred[:, 0, 0],
            "pair_chains_iptm": {0: {0: x_pred[:, 0, 0] * 10}},
        }

    # Row b * multiplicity + s holds sample s of record b, tagged with its row
    x_pred = (
        torch.arange(batch_size * multiplicity).float().view(-1, 1, 1).expand(-1, 1, 3)
    )

    out = ConfidenceModule.forward(
        SimpleNamespace(forward=one_sample_of_every_record),
        s_inputs=None,
        s=None,
        z=torch.zeros(batch_size, 1, 1, 1),
        x_pred=x_pred,
        feats={},
        pred_distogram_logits=None,
        multiplicity=multiplicity,
        run_sequentially=True,
    )

    assert pass_sizes == [batch_size] * multiplicity
    assert torch.equal(out["ptm"], x_pred[:, 0, 0])
    assert torch.equal(out["pair_chains_iptm"][0][0], x_pred[:, 0, 0] * 10)
