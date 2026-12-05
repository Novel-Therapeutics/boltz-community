from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from boltz.data.module.inferencev2 import (
    Boltz2InferenceDataModule,
)
from boltz.data.types import Manifest


def test_predict_dataloader_uses_configured_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("boltz.data.module.inferencev2.load_canonicals", lambda _: {})

    data_module = Boltz2InferenceDataModule(
        manifest=Manifest(records=[]),
        target_dir=tmp_path / "structures",
        msa_dir=tmp_path / "msa",
        mol_dir=tmp_path / "mols",
        num_workers=0,
        batch_size=3,
    )

    assert data_module.predict_dataloader().batch_size == 3


def test_predict_dataloader_defaults_to_batch_size_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("boltz.data.module.inferencev2.load_canonicals", lambda _: {})

    data_module = Boltz2InferenceDataModule(
        manifest=Manifest(records=[]),
        target_dir=tmp_path / "structures",
        msa_dir=tmp_path / "msa",
        mol_dir=tmp_path / "mols",
        num_workers=0,
    )

    assert data_module.predict_dataloader().batch_size == 1


def test_affinity_predict_dataloader_rejects_batch_size_above_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("boltz.data.module.inferencev2.load_canonicals", lambda _: {})

    with pytest.raises(
        ValueError, match="Affinity inference only supports batch_size=1."
    ):
        Boltz2InferenceDataModule(
            manifest=Manifest(records=[]),
            target_dir=tmp_path / "structures",
            msa_dir=tmp_path / "msa",
            mol_dir=tmp_path / "mols",
            num_workers=0,
            batch_size=2,
            affinity=True,
        )


def test_record_scope_does_not_depend_on_worker_seed(
    monkeypatch: pytest.MonkeyPatch,
):
    base_seed = 1234
    monkeypatch.setattr(
        "torch.utils.data.get_worker_info",
        lambda: SimpleNamespace(id=2, seed=base_seed + 2),
    )

    from boltz.prediction.seeding import configuration, rng_scope

    policy = configuration(base_seed, 1)
    with rng_scope(policy, features=True):
        draws = torch.rand(5)
    torch.rand(7)
    with rng_scope(policy, features=True):
        assert torch.equal(draws, torch.rand(5))


def test_record_scope_outside_a_worker_restores_the_state(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("torch.utils.data.get_worker_info", lambda: None)

    state = torch.get_rng_state()
    from boltz.prediction.seeding import configuration, rng_scope

    with rng_scope(configuration(0, 1), features=True):
        torch.rand(5)

    assert torch.equal(torch.get_rng_state(), state)
