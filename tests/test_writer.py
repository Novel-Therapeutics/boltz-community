import json
from pathlib import Path

import numpy as np
import pytest
import torch
from gemmi import cif

from boltz.data import const
from boltz.data.types import (
    AffinityInfo,
    AtomV2,
    BondV2,
    Chain,
    ChainInfo,
    Coords,
    Ensemble,
    Interface,
    Record,
    Residue,
    StructureInfo,
    StructureV2,
)
from boltz.data.write.writer import (
    BoltzAffinityWriter,
    BoltzWriter,
    _select_prediction_value,
)

from boltz.model.models.boltz2 import Boltz2


def _make_minimal_structure_v2() -> StructureV2:
    atoms = np.zeros(1, dtype=AtomV2)
    atoms[0]["name"] = "C1"
    atoms[0]["element"] = 6
    atoms[0]["coords"] = [0.0, 0.0, 0.0]
    atoms[0]["is_present"] = True

    residues = np.zeros(1, dtype=Residue)
    residues[0]["name"] = "LIG"
    residues[0]["res_type"] = 0
    residues[0]["res_idx"] = 0
    residues[0]["atom_idx"] = 0
    residues[0]["atom_num"] = 1
    residues[0]["atom_center"] = 0
    residues[0]["atom_disto"] = 0
    residues[0]["is_standard"] = False
    residues[0]["is_present"] = True

    chains = np.zeros(1, dtype=Chain)
    chains[0]["name"] = "A"
    chains[0]["mol_type"] = const.chain_type_ids["NONPOLYMER"]
    chains[0]["entity_id"] = 0
    chains[0]["sym_id"] = 0
    chains[0]["asym_id"] = 0
    chains[0]["atom_idx"] = 0
    chains[0]["atom_num"] = 1
    chains[0]["res_idx"] = 0
    chains[0]["res_num"] = 1
    chains[0]["cyclic_period"] = 0

    coords = np.array([([0.0, 0.0, 0.0],)], dtype=Coords)
    ensemble = np.zeros(1, dtype=Ensemble)
    ensemble[0]["atom_coord_idx"] = 0
    ensemble[0]["atom_num"] = 1

    return StructureV2(
        atoms=atoms,
        bonds=np.array([], dtype=BondV2),
        residues=residues,
        chains=chains,
        interfaces=np.array([], dtype=Interface),
        mask=np.ones(1, dtype=bool),
        coords=coords,
        ensemble=ensemble,
    )


def _make_record(record_id: str, affinity: AffinityInfo | None = None) -> Record:
    return Record(
        id=record_id,
        structure=StructureInfo(),
        chains=[
            ChainInfo(
                chain_id=0,
                chain_name="A",
                mol_type=const.chain_type_ids["NONPOLYMER"],
                cluster_id=0,
                msa_id=-1,
                num_residues=1,
            )
        ],
        interfaces=[],
        affinity=affinity,
    )


def test_select_prediction_value_serializes_nan_as_null():
    summary = {
        0: torch.tensor([float("nan")]),
        1: {
            0: torch.tensor([1.5]),
            1: torch.tensor([2.5]),
        },
    }

    assert _select_prediction_value(summary, 0) == {
        0: None,
        1: {
            0: 1.5,
            1: 2.5,
        },
    }


@pytest.mark.parametrize("samples", [1, 2])
def test_boltz_writer_ranks_and_splits_batched_predictions(tmp_path: Path, samples):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir()
    ids = ["record_a", "record_b"]
    structure = _make_minimal_structure_v2()
    for record_id in ids:
        structure.dump(data_dir / f"{record_id}.npz")

    writer = BoltzWriter(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        output_format="mmcif",
        boltz2=True,
        write_embeddings=True,
    )
    # A falls back to pTM (including near-zero iPTM). B has nonzero iPTM
    # in one sample, so that record uses iPTM for both samples.
    rows = [0, 3] if samples == 1 else [0, 1, 2, 3]
    scores = torch.tensor([0.8, 0.79, 0.98, 0.78])[rows]
    plddt = torch.tensor([[0.1], [0.2], [0.3], [0.4]])[rows]
    pair_metric = {0: {0: torch.tensor([0.2, 0.9, 0.8, 0.1])[rows]}}
    output = {
        "sample_atom_coords": torch.tensor(
            [
                [[1.0, 0.0, 0.0], [99.0, 0.0, 0.0]],
                [[2.0, 0.0, 0.0], [99.0, 0.0, 0.0]],
                [[99.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                [[99.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
            ]
        )[rows],
        "s": torch.arange(4).view(2, 1, 2),
        "z": torch.arange(4).view(2, 1, 1, 2),
        "plddt": plddt,
        "pae": torch.tensor([1.0, 2.0, 3.0, 4.0])[rows].view(-1, 1, 1),
        "pde": torch.tensor([10.0, 20.0, 30.0, 40.0])[rows].view(-1, 1, 1),
        "ptm": torch.tensor([0.4, 0.8, 0.1, 0.8])[rows],
        "iptm": torch.tensor([0.0, 5e-9, 0.0, 0.6])[rows],
        "ligand_iptm": torch.zeros(2 * samples),
        "protein_iptm": torch.zeros(2 * samples),
        "complex_plddt": scores,
        "complex_iplddt": scores,
        "complex_pde": scores,
        "complex_ipde": scores,
        "pair_chains_iptm": pair_metric,
        "complex_pae": scores,
        "complex_ipae": scores,
        "chains_pae": {0: scores},
        "pair_chains_pae": pair_metric,
    }
    batch = {
        "record": [_make_record(record_id) for record_id in ids],
        "atom_pad_mask": torch.tensor([[True, False], [False, True]]),
        "token_pad_mask": torch.ones(2, 1),
    }

    class FixedOutputModel:
        predict_step = Boltz2.predict_step
        confidence_prediction = True
        alpha_pae = 1
        affinity_prediction = False

        def __init__(self):
            self.predict_args = {
                "recycling_steps": 0,
                "sampling_steps": 2,
                "diffusion_samples": samples,
                "max_parallel_samples": 1,
            }

        def __call__(self, _batch, **kwargs):
            assert kwargs["run_confidence_sequentially"]
            return output

    prediction = FixedOutputModel().predict_step(batch, batch_idx=0)
    writer.write_on_batch_end(
        trainer=None,
        pl_module=None,
        prediction=prediction,
        batch_indices=[],
        batch=batch,
        batch_idx=0,
        dataloader_idx=0,
    )

    # Rank order within each record and expected confidence scores.
    rankings = (
        [[(0, 0.72)], [(1, 0.744)]]
        if samples == 1
        else [[(1, 0.792), (0, 0.72)], [(2, 0.784), (3, 0.744)]]
    )
    for record, (record_id, ranking) in enumerate(zip(ids, rankings, strict=True)):
        record_dir = out_dir / record_id
        for rank, (row, score) in enumerate(ranking):
            suffix = f"{record_id}_model_{rank}"
            confidence = json.loads(
                (record_dir / f"confidence_{suffix}.json").read_text()
            )
            assert confidence["confidence_score"] == pytest.approx(score)
            pair_score = pair_metric[0][0][row].item()
            assert confidence["pair_chains_iptm"]["0"]["0"] == pytest.approx(pair_score)
            assert confidence["pair_chains_pae"]["0"]["0"] == pytest.approx(pair_score)

            block = cif.read_file(str(record_dir / f"{suffix}.cif")).sole_block()
            assert [float(x) for x in block.find_values("_atom_site.Cartn_x")] == [
                rows[row] + 1
            ]
            for field in ("plddt", "pae", "pde"):
                with np.load(record_dir / f"{field}_{suffix}.npz") as result:
                    np.testing.assert_array_equal(
                        result[field], output[field][row].numpy()
                    )

        with np.load(record_dir / f"embeddings_{record_id}.npz") as embeddings:
            for key in ("s", "z"):
                np.testing.assert_array_equal(
                    embeddings[key], output[key][record].numpy()
                )


def test_boltz_writer_preserves_single_record_embedding_shape(tmp_path: Path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir()
    out_dir.mkdir()

    structure = _make_minimal_structure_v2()
    structure.dump(data_dir / "record_a.npz")

    writer = BoltzWriter(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        output_format="mmcif",
        boltz2=True,
        write_embeddings=True,
    )

    prediction = {
        "exception": False,
        "coords": torch.tensor([[[0.0, 0.0, 0.0]]]),
        "masks": torch.ones(1, 1, dtype=torch.bool),
        "s": torch.arange(6, dtype=torch.float32).reshape(1, 2, 3),
        "z": torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2),
    }
    batch = {
        "record": [_make_record("record_a")],
    }

    writer.write_on_batch_end(
        trainer=None,
        pl_module=None,
        prediction=prediction,
        batch_indices=[],
        batch=batch,
        batch_idx=0,
        dataloader_idx=0,
    )

    embeddings = np.load(out_dir / "record_a" / "embeddings_record_a.npz")
    assert embeddings["s"].shape == (1, 2, 3)
    assert embeddings["z"].shape == (1, 1, 2, 2)


def test_affinity_writer_uses_per_copy_output_name(tmp_path: Path):
    writer = BoltzAffinityWriter(
        data_dir=str(tmp_path / "data"),
        output_dir=str(tmp_path / "out"),
    )

    batch = {
        "record": [
            _make_record(
                "record_a",
                affinity=AffinityInfo(
                    chain_id=0,
                    mw=123.4,
                    chain_name="L2",
                    output_id="record_a_L2",
                ),
            )
        ],
    }
    prediction = {
        "exception": False,
        "affinity_pred_value": torch.tensor(1.25),
        "affinity_probability_binary": torch.tensor(0.75),
    }

    writer.write_on_batch_end(
        trainer=None,
        pl_module=None,
        prediction=prediction,
        batch_indices=[],
        batch=batch,
        batch_idx=0,
        dataloader_idx=0,
    )

    path = tmp_path / "out" / "record_a" / "affinity_record_a_L2.json"
    with path.open() as f:
        affinity = json.load(f)

    assert affinity["binder_chain"] == "L2"
    assert affinity["affinity_pred_value"] == pytest.approx(1.25)
