"""Seed policy boundary and generator lifetime regression tests."""

import random

from click.testing import CliRunner
import numpy as np
import pytest
import torch

from boltz.main import cli
from boltz.prediction import seeding


def draws():
    return random.random(), np.random.random(7), torch.rand(9)


def assert_equal(left, right):
    assert left[0] == right[0]
    np.testing.assert_array_equal(left[1], right[1])
    torch.testing.assert_close(left[2], right[2], rtol=0, atol=0)


def test_versioned_domains_have_stable_encoding():
    assert [
        seeding.domain_seed(123, domain)
        for domain in (
            "structure-features",
            "structure-model",
            "affinity-features",
            "affinity-model",
        )
    ] == [
        4571405852129736864,
        13795801330945570823,
        8590100360931913117,
        10339262015011737314,
    ]
    assert seeding.EMBEDDING_SEED == 68956298


@pytest.mark.parametrize("seed", [None, -1, 2**32, True, 1.5])
def test_record_policy_rejects_ambiguous_seeds(seed):
    with pytest.raises(ValueError, match="explicit seed"):
        seeding.configuration(seed, 1)


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_record_policy_accepts_uint32_boundaries(seed):
    assert seeding.configuration(seed, 1)["seed"] == seed


@pytest.mark.parametrize("features", [False, True])
def test_scope_restores_all_host_rngs_threads_and_exceptions(features):
    before = seeding.capture_rng_state()
    count = torch.get_num_threads()
    expected = draws()
    seeding.restore_rng_state(before)
    with pytest.raises(RuntimeError, match="feature or model failure"):
        with seeding.rng_scope(
            seeding.configuration(91, 2), features=features, device="cpu"
        ):
            assert torch.get_num_threads() == (1 if features else 2)
            draws()
            raise RuntimeError("feature or model failure")
    assert torch.get_num_threads() == count
    assert_equal(expected, draws())


def test_features_do_not_query_or_seed_accelerators(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("feature worker touched accelerator state")

    for kind in ("cuda", "mps", "xpu"):
        backend = getattr(torch, kind)
        for name in ("is_available", "get_rng_state", "manual_seed"):
            monkeypatch.setattr(backend, name, forbidden)
    with seeding.rng_scope(seeding.configuration(12, 1), features=True):
        first = draws()
    with seeding.rng_scope(seeding.configuration(12, 3), features=True):
        assert_equal(first, draws())


def test_restoration_failure_preserves_the_original_exception(monkeypatch):
    original = seeding.restore_rng_state

    def failing(state):
        original(state)
        raise RuntimeError("restoration failure")

    monkeypatch.setattr(seeding, "restore_rng_state", failing)
    with pytest.raises(ValueError, match="original") as caught:
        with seeding.rng_scope(seeding.configuration(1, 1)):
            raise ValueError("original")
    assert "restoration failure" in caught.value.__notes__[0]


@pytest.mark.parametrize("kind", [
    pytest.param("cuda", marks=pytest.mark.cuda),
    pytest.param("mps", marks=pytest.mark.mps),
    pytest.param("xpu", marks=pytest.mark.xpu),
])
def test_active_accelerator_generator_replays_and_restores(kind):
    backend = getattr(torch, kind)
    available = torch.backends.mps.is_available() if kind == "mps" else backend.is_available()
    if not available:
        pytest.skip(f"requires {kind}")
    device = torch.device(kind if kind == "mps" else f"{kind}:{backend.device_count()-1}")
    host = torch.get_rng_state()
    before = seeding.capture_rng_state(device)
    unrelated = backend.get_rng_state(0) if kind != "mps" and device.index != 0 else None
    outputs = []
    for _ in range(2):
        with seeding.rng_scope(seeding.configuration(17, 1), device=device):
            outputs.append(torch.randn(13, device=device).cpu())
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert torch.equal(host, torch.get_rng_state())
    assert torch.equal(before["device"][2], seeding.capture_rng_state(device)["device"][2])
    if unrelated is not None:
        assert torch.equal(unrelated, backend.get_rng_state(0))


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--seed", "-1"],
        ["--seed", "1", "--batch_size", "2"],
        ["--seed", "1", "--override"],
    ],
)
def test_cli_refuses_invalid_policy_before_input_or_downloads(
    tmp_path, monkeypatch, options
):
    monkeypatch.setattr(
        "boltz.main.download_boltz2", lambda *_: pytest.fail("unexpected download")
    )
    input_path = tmp_path / "unparsed.yaml"
    input_path.touch()
    result = CliRunner().invoke(
        cli, ["predict", str(input_path), "--seed_policy", "record-v1", *options]
    )
    assert result.exit_code != 0
    assert "record-v1 requires" in result.output
