from types import SimpleNamespace

import pytest
import torch

from boltz.model.modules.confidence import (
    _concat_confidence_outputs as concat_confidence_v1,
)
from boltz.model.modules import confidencev2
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
        assert kwargs == {
            "multiplicity": 1,
            "run_sequentially": False,
            "use_kernels": True,
        }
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
        use_kernels=True,
    )

    assert pass_sizes == [batch_size] * multiplicity
    assert torch.equal(out["ptm"], x_pred[:, 0, 0])
    assert torch.equal(out["pair_chains_iptm"][0][0], x_pred[:, 0, 0] * 10)


@pytest.mark.parametrize("batch_size", [1, 2])
@torch.no_grad()
def test_sequential_confidence_matches_real_single_sample_passes(batch_size, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        module = ConfidenceModule(
            token_s=8,
            token_z=4,
            pairformer_args={"num_blocks": 1, "num_heads": 2},
            confidence_args={"use_separate_heads": True},
            return_latent_feats=True,
        ).eval()
        # Distance conditioning is zero-initialized in the untrained module.
        module.dist_bin_pairwise_embed.weight.normal_()
        # Shift the cross-chain PAE below the cutoff while preserving sample variation.
        module.confidence_heads.to_pae_inter_logits.register_forward_hook(
            lambda _mod, _inputs, logits: logits - torch.arange(logits.shape[-1]) / 4
        )
        s_inputs = torch.randn(batch_size, 4, 8)
        s = torch.randn_like(s_inputs)
        z = torch.randn(batch_size, 4, 4, 4)
        distogram = torch.randn(batch_size, 4, 4, 64)
        centers = torch.randn(batch_size, 3, 4, 3) * 6
    frame_offsets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    coords = (centers.unsqueeze(-2) + frame_offsets).flatten(2, 3)

    # One padded monomer and one longer two-chain record.
    pad = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0] * 4])[:batch_size]
    atom_pad = pad.repeat_interleave(3, dim=1)
    atom_to_token = torch.eye(4).repeat_interleave(3, dim=0)
    atom_to_token = atom_to_token * atom_pad.unsqueeze(-1)
    token_to_rep_atom = torch.eye(12)[1::3].unsqueeze(0) * pad.unsqueeze(-1)
    coords = coords * atom_pad[:, None, :, None]
    feats = {
        "asym_id": torch.tensor([[0, 0, 0, 0], [0, 0, 1, 1]])[:batch_size],
        "mol_type": torch.zeros(batch_size, 4, dtype=torch.long),
        "residue_index": torch.arange(4).expand(batch_size, -1),
        "ref_element": torch.nn.functional.one_hot(
            torch.full((batch_size, 12), 6), 128
        ),
        "frames_idx": torch.arange(12).view(4, 3).expand(batch_size, -1, -1),
        "atom_to_token": atom_to_token,
        "token_to_rep_atom": token_to_rep_atom,
        "token_pad_mask": pad,
        "atom_pad_mask": atom_pad,
    }

    batched = module(
        s_inputs,
        s,
        z,
        coords.flatten(0, 1),
        feats,
        distogram,
        multiplicity=3,
        run_sequentially=True,
        write_ipsae=True,
    )
    single_passes = [
        module(s_inputs, s, z, coords[:, sample], feats, distogram, write_ipsae=True)
        for sample in range(3)
    ]

    def assert_sample(actual, expected, index, record):
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                assert_sample(actual[key], expected[key], index, record)
        else:
            torch.testing.assert_close(actual[index], expected[record], equal_nan=True)

    for record in range(batch_size):
        for sample, single in enumerate(single_passes):
            assert_sample(batched, single, record * 3 + sample, record)

    # Ensure that the fixture distinguishes samples and exercises a real
    # interchain output rather than the confidence head's all-zero fallback.
    assert not torch.equal(batched["pae"][0], batched["pae"][1])
    assert batched["iptm"][0] == 0
    if batch_size == 2:
        assert torch.all(batched["iptm"][3:] > 0)
        assert torch.isfinite(batched["pair_chains_pae"][0][1][3:]).all()
        scores = batched["pair_chains_ipsae_directional"][0][1]
        assert scores[:3].isnan().all()
        assert (scores[3:] > 0).all()
        assert torch.unique(scores[3:]).numel() == 3

        def fail_frames(*args, **kwargs):
            raise ValueError("synthetic frame construction failure")

        monkeypatch.setattr(confidencev2, "compute_frame_pred", fail_frames)
        inputs = s_inputs, s, z, coords[:, 0], feats, distogram
        failed_frames = module(*inputs, write_ipsae=True)
        baseline = module(*inputs)
        assert set(failed_frames) - set(baseline) == {
            "pair_chains_ipsae", "pair_chains_ipsae_directional",
        }
        for key in baseline:
            for record in range(batch_size):
                assert_sample(failed_frames[key], baseline[key], record, record)
        assert failed_frames["pair_chains_ipsae"][0][1].isnan().all()
        assert failed_frames["pair_chains_ipsae_directional"][0][1].isnan().all()
        assert failed_frames["pair_chains_ipsae_directional"][1][0].isnan().all()
