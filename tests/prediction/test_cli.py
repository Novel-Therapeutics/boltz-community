"""Native CLI lifecycle with parsed inputs and real random-weight CPU models."""

from collections import Counter

from click.testing import CliRunner
import pytest
import torch

from boltz.main import cli
from boltz.model.models.boltz2 import Boltz2
from .test_record_integration import small_model, synthetic_assets


@pytest.fixture
def native_run(tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    cache = tmp_path / "cache"
    synthetic_assets(cache)
    (cache / "boltz2_conf.ckpt").write_bytes(b"synthetic structure model")
    (cache / "boltz2_aff.ckpt").write_bytes(b"synthetic affinity model")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for index in range(10):
        (inputs / f"case{index}.yaml").write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: AAA\n      msa: empty\n"
            "  - ligand:\n      id: L\n      smiles: CCO\nproperties:\n  - affinity:\n      binder: L\n"
        )
    monkeypatch.setattr("boltz.main.download_boltz2", lambda *_: None)
    failures = {"structure": set(), "affinity": set()}
    loads, calls = [], []

    def load(_checkpoint, **kwargs):
        policy = kwargs["predict_args"]["record_seed"]
        phase = policy["phase"]
        loads.append(phase)
        model = small_model(True, policy, affinity=phase == "affinity")
        model.predict_args = kwargs["predict_args"]
        actual = model.predict_step

        def predict(batch, *args, **kw):
            slot = batch["record"][0].id
            calls.append((phase, slot))
            # Exercise the writer's existing known-failure sentinel. Successful
            # records still execute the real model, sampler and confidence/head.
            if slot in failures[phase]:
                return {"exception": True}
            return actual(batch, *args, **kw)

        model.predict_step = predict
        return model

    monkeypatch.setattr(Boltz2, "load_from_checkpoint", load)
    arguments = [
        "predict",
        str(inputs),
        "--cache",
        str(cache),
        "--out_dir",
        str(tmp_path),
        "--accelerator",
        "cpu",
        "--num_workers",
        "0",
        "--seed",
        "17",
        "--seed_policy",
        "record-v1",
        "--recycling_steps",
        "1",
        "--sampling_steps",
        "2",
        "--diffusion_samples",
        "1",
        "--sampling_steps_affinity",
        "2",
        "--diffusion_samples_affinity",
        "1",
        "--no_kernels",
    ]

    def run(extra=()):
        return CliRunner().invoke(cli, [*arguments, *extra])

    yield run, failures, loads, calls, tmp_path / "boltz_results_inputs"
    torch.set_num_threads(previous)


def test_known_structure_and_affinity_failures_do_not_starve_later_phases(native_run):
    run, failures, loads, calls, root = native_run
    failures["structure"].add("case0")
    failures["affinity"].add("case1")
    result = run()
    assert result.exit_code == 1, result.output
    assert "case0: structure prediction failed" in result.output
    assert "case1: affinity prediction failed" in result.output
    assert loads == ["structure", "affinity"]
    assert Counter(phase for phase, _ in calls) == {"structure": 10, "affinity": 9}
    assert len(list((root / "predictions").glob("*/affinity_*.json"))) == 8
    receipts = root / ".boltz-record-v1/receipts"
    historical = {str(path): path.read_bytes() for path in receipts.rglob("*.json")}
    calls.clear()
    loads.clear()
    result = run()
    assert result.exit_code == 1, result.output
    assert calls == [("structure", "case0"), ("affinity", "case1")]
    assert loads == ["structure", "affinity"]
    failures["structure"].clear()
    failures["affinity"].clear()
    calls.clear()
    result = run()
    assert result.exit_code == 0, result.output
    assert calls == [
        ("structure", "case0"),
        ("affinity", "case0"),
        ("affinity", "case1"),
    ]
    for path, data in historical.items():
        assert __import__("pathlib").Path(path).read_bytes() == data
    calls.clear()
    loads.clear()
    result = run()
    assert result.exit_code == 0, result.output
    assert calls == [] and loads == []


def test_completed_runtime_seed_and_reporting_mismatches_do_not_dispatch(
    native_run, monkeypatch
):
    run, _, loads, calls, root = native_run
    result = run()
    assert result.exit_code == 0, result.output
    previous = {
        str(path): path.read_bytes()
        for path in (root / "predictions").rglob("*")
        if path.is_file()
    }
    calls.clear()
    loads.clear()
    for extra in (("--seed", "18"), ("--output_format", "pdb")):
        result = run(extra)
        assert result.exit_code == 1, result.output
        assert (
            "incompatible structure" in result.output
            or "reporting change" in result.output
        )
        assert calls == [] and loads == []
    from boltz.prediction import provenance

    original = provenance.inspect_runtime

    def changed(*args):
        facts, devices = original(*args)
        return {**facts, "different_runtime": True}, devices

    monkeypatch.setattr(provenance, "inspect_runtime", changed)
    result = run()
    assert result.exit_code == 1, result.output
    assert calls == [] and loads == []
    for path, data in previous.items():
        assert __import__("pathlib").Path(path).read_bytes() == data
