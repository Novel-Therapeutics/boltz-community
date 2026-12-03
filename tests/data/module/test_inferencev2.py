from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from boltz.data.module.inferencev2 import (
    Boltz2InferenceDataModule,
    reseed_as_first_worker_item,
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

    with pytest.raises(ValueError, match="Affinity inference only supports batch_size=1."):
        Boltz2InferenceDataModule(
            manifest=Manifest(records=[]),
            target_dir=tmp_path / "structures",
            msa_dir=tmp_path / "msa",
            mol_dir=tmp_path / "mols",
            num_workers=0,
            batch_size=2,
            affinity=True,
        )


def test_reseed_gives_any_worker_the_state_worker_zero_starts_from(
    monkeypatch: pytest.MonkeyPatch,
):
    base_seed = 1234
    monkeypatch.setattr(
        "torch.utils.data.get_worker_info",
        lambda: SimpleNamespace(id=2, seed=base_seed + 2),
    )

    torch.rand(5)
    reseed_as_first_worker_item()
    draws = torch.rand(5)

    torch.manual_seed(base_seed)
    assert torch.equal(draws, torch.rand(5))


def test_reseed_outside_a_worker_leaves_the_state_alone(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr("torch.utils.data.get_worker_info", lambda: None)

    state = torch.get_rng_state()
    reseed_as_first_worker_item()

    assert torch.equal(torch.get_rng_state(), state)
