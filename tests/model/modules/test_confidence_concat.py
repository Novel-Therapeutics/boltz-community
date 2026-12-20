from itertools import count
from types import SimpleNamespace

import pytest
import torch
from pytorch_lightning import LightningModule

from boltz.data import const
from boltz.data.write.writer import BoltzWriter
from boltz.model.models.boltz2 import Boltz2
from boltz.model.modules import confidencev2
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


@pytest.fixture
def confidence_inputs(request):
    batch_size = request.param
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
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

    return module, (s_inputs, s, z, coords, feats, distogram)


@pytest.mark.parametrize("confidence_inputs", [1, 2], indirect=True)
@torch.no_grad()
def test_sequential_confidence_matches_real_single_sample_passes(confidence_inputs):
    module, (s_inputs, s, z, coords, feats, distogram) = confidence_inputs
    batch_size = coords.shape[0]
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

    # The padded monomer has genuine zero iPTM and no valid interchain PAE.
    assert not torch.equal(batched["pae"][0], batched["pae"][1])
    assert batched["iptm"][0] == 0
    if batch_size == 2:
        assert torch.all(batched["iptm"][3:] > 0)
        pair_pae = batched["pair_chains_pae"][0][1]
        assert pair_pae[:3].isnan().all()
        assert pair_pae[3:].isfinite().all()
        scores = batched["pair_chains_ipsae_directional"][0][1]
        assert scores[:3].isnan().all()
        assert (scores[3:] > 0).all()
        assert torch.unique(scores[3:]).numel() == 3


@pytest.mark.parametrize(
    ("confidence_inputs", "site", "failed_sample", "write_ipsae"),
    [(1, "compute_frame_pred", 0, True), (2, "compute_ptms", 1, False)],
    indirect=["confidence_inputs"],
)
@torch.no_grad()
def test_confidence_errors_preserve_original_exception(
    confidence_inputs, site, failed_sample, write_ipsae, monkeypatch
):
    module, (s_inputs, s, z, coords, feats, distogram) = confidence_inputs
    original = getattr(confidencev2, site)
    failure = ValueError("synthetic confidence failure")
    sample = count()

    def fail(*args, **kwargs):
        if next(sample) == failed_sample:
            raise failure
        return original(*args, **kwargs)

    monkeypatch.setattr(confidencev2, site, fail)
    with pytest.raises(ValueError, match="synthetic confidence failure") as caught:
        module(
            s_inputs,
            s,
            z,
            coords.flatten(0, 1),
            feats,
            distogram,
            multiplicity=3,
            run_sequentially=True,
            write_ipsae=write_ipsae,
        )
    assert caught.value is failure
    assert next(sample) == failed_sample + 1


@pytest.mark.parametrize("confidence_inputs", [1], indirect=True)
@torch.no_grad()
def test_confidence_propagates_inner_nonpolymer_frame_assignment_error(
    confidence_inputs, capsys
):
    module, (s_inputs, s, z, coords, feats, distogram) = confidence_inputs
    feats["mol_type"] = torch.full_like(
        feats["mol_type"], const.chain_type_ids["NONPOLYMER"]
    )
    # Nine valid atoms in the chain cannot be assigned to one frame row.
    feats["frames_idx"] = feats["frames_idx"][:, :1]
    with pytest.raises(RuntimeError, match="expanded size"):
        module(s_inputs, s, z, coords[:, 0], feats, distogram)

    frames, _ = confidencev2.compute_frame_pred(
        coords[:, 0],
        feats["frames_idx"],
        dict(feats, pdb_id="legacy"),
        multiplicity=1,
        inference=True,
    )
    assert torch.equal(frames[:, 0], feats["frames_idx"])
    assert "Failed to process legacy" in capsys.readouterr().out


@pytest.mark.parametrize("confidence_inputs", [2], indirect=True)
@torch.no_grad()
def test_confidence_oom_skips_every_record_in_legacy_batch(
    confidence_inputs, monkeypatch, tmp_path, capsys
):
    module, (s_inputs, s, z, coords, feats, distogram) = confidence_inputs
    original_ptms = confidencev2.compute_ptms
    sample = count()

    def fail_later(*args, **kwargs):
        if next(sample) == 1:
            raise RuntimeError("CPU out of memory\nsynthetic allocation detail")
        return original_ptms(*args, **kwargs)

    def forward(batch, *, diffusion_samples, run_confidence_sequentially, **kwargs):
        return module(
            s_inputs,
            s,
            z,
            coords.flatten(0, 1),
            batch,
            distogram,
            multiplicity=diffusion_samples,
            run_sequentially=run_confidence_sequentially,
        )

    model = Boltz2.__new__(Boltz2)
    LightningModule.__init__(model)
    model.predict_args = dict(
        recycling_steps=1, sampling_steps=1, diffusion_samples=3, max_parallel_samples=1
    )
    monkeypatch.setattr(model, "forward", forward)
    monkeypatch.setattr(confidencev2, "compute_ptms", fail_later)
    feats["record"] = [SimpleNamespace(id="first"), SimpleNamespace(id="second")]

    prediction = model.predict_step(feats, 0)
    assert prediction == {"exception": True}
    assert next(sample) == 2
    assert capsys.readouterr().out.splitlines() == [
        "| WARNING: ran out of memory, skipping batch: CPU out of memory synthetic allocation detail"
    ]

    writer = BoltzWriter(tmp_path, tmp_path / "out", boltz2=True)
    writer.write_on_batch_end(None, model, prediction, [], feats, 0, 0)
    assert writer.failed == 2
    assert not list(writer.output_dir.iterdir())
