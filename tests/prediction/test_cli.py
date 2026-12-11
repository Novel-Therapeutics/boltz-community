"""Native CLI lifecycle with parsed inputs and real random-weight CPU models."""

from collections import Counter
from pathlib import Path

from click.testing import CliRunner
import pytest
import torch

from boltz.main import cli
from boltz.model.models.boltz1 import Boltz1
from boltz.model.models.boltz2 import Boltz2
from .test_record_integration import small_model, synthetic_assets
from .test_template_order import _fixture_pdb


@pytest.fixture
def native_run(tmp_path, monkeypatch, request):
    model_name, count, default_out = getattr(request, "param", ("boltz2", 10, False))
    boltz2 = model_name == "boltz2"
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    cache = tmp_path / "cache"
    synthetic_assets(cache)
    (cache / f"{model_name}_conf.ckpt").write_bytes(b"synthetic structure model")
    (cache / "boltz2_aff.ckpt").write_bytes(b"synthetic affinity model")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for index in range(count):
        content = "version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: AAA\n      msa: empty\n"
        if boltz2 and not default_out:
            content += "  - ligand:\n      id: L\n      smiles: CCO\nproperties:\n  - affinity:\n      binder: L\n"
        (inputs / f"case{index}.yaml").write_text(content)
    monkeypatch.setattr(f"boltz.main.download_{model_name}", lambda *_: None)
    failures = {"structure": set(), "affinity": set()}
    loads, calls = [], []

    def load(_checkpoint, **kwargs):
        policy = kwargs["predict_args"]["record_seed"]
        phase = policy["phase"]
        loads.append(phase)
        model = small_model(boltz2, policy, affinity=phase == "affinity")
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

    monkeypatch.setattr(Boltz2 if boltz2 else Boltz1, "load_from_checkpoint", load)
    target = inputs / "case0.yaml" if default_out else inputs
    arguments = [
        "predict",
        str(target.relative_to(tmp_path) if default_out else target),
        "--cache",
        str(cache),
        "--model",
        model_name,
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

    if default_out:
        monkeypatch.chdir(tmp_path)
    else:
        arguments += ["--out_dir", str(tmp_path)]

    def run(extra=()):
        return CliRunner().invoke(cli, [*arguments, *extra])

    yield run, failures, loads, calls, tmp_path / f"boltz_results_{target.stem}"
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
    failures["affinity"].clear()
    calls.clear()
    loads.clear()
    result = run(("--output_format", "pdb"))
    assert result.exit_code == 1, result.output
    assert "case1: reporting change cannot be materialized" in result.output
    assert "case1: no verified structure for affinity" not in result.output
    assert calls == [("structure", "case0"), ("affinity", "case1")]
    assert loads == ["structure", "affinity"]
    assert (root / "predictions/case1/affinity_case1.json").exists()
    failures["structure"].clear()
    failures["affinity"].clear()
    calls.clear()
    result = run()
    assert result.exit_code == 0, result.output
    assert calls == [
        ("structure", "case0"),
        ("affinity", "case0"),
    ]
    for path, data in historical.items():
        assert Path(path).read_bytes() == data
    calls.clear()
    loads.clear()
    result = run()
    assert result.exit_code == 0, result.output
    assert calls == [] and loads == []


@pytest.mark.parametrize("native_run", [("boltz2", 2, False)], indirect=True)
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
    for extra, reason in (
        (("--seed", "18"), "incompatible structure identity"),
        (("--output_format", "pdb"), "reporting change cannot be materialized"),
    ):
        result = run(extra)
        assert result.exit_code == 1, result.output
        assert reason in result.output
        assert calls == [] and loads == []
    from boltz.prediction import provenance

    original = provenance.inspect_runtime

    def changed(*args):
        facts, devices = original(*args)
        return {**facts, "different_runtime": True}, devices

    monkeypatch.setattr(provenance, "inspect_runtime", changed)
    result = run()
    assert result.exit_code == 1, result.output
    assert "incompatible structure identity" in result.output
    assert calls == [] and loads == []
    for path, data in previous.items():
        assert Path(path).read_bytes() == data


@pytest.mark.parametrize("native_run", [("boltz2", 1, True)], indirect=True)
def test_default_output_stages_relative_template_and_surfaces_refusals(native_run):
    run, _, loads, calls, root = native_run
    input_dir = root.parent / "inputs"
    source = _fixture_pdb(input_dir)
    source.rename(input_dir / "empty")
    input_file = input_dir / "case0.yaml"
    input_file.write_text(input_file.read_text() + "templates:\n  - pdb: empty\n")

    result = run()
    assert result.exit_code == 0, result.output
    assert calls == [("structure", "case0")] and loads == ["structure"]
    assert (root / "processed/templates/case0_T/0.npz").is_file()
    receipt = root / ".boltz-record-v1/receipts/preparation/case0.json"
    original = receipt.read_bytes()

    calls.clear()
    loads.clear()
    template = input_dir / "empty"
    template.write_text(template.read_text().replace("4.958", "7.958"))
    result = run()
    assert result.exit_code == 1, result.output
    assert (
        "case0: incompatible preparation identity; use a fresh result directory"
        in result.output
    )
    assert receipt.read_bytes() == original
    assert calls == [] and loads == []


@pytest.mark.parametrize("native_run", [("boltz1", 2, False)], indirect=True)
def test_boltz1_cli_records_both_slots_and_resumes_without_model(native_run):
    run, _, loads, calls, root = native_run
    first = run()
    assert first.exit_code == 0, first.output
    assert calls == [("structure", "case0"), ("structure", "case1")]
    assert loads == ["structure"]
    receipts = root / ".boltz-record-v1/receipts/structure"
    original = {path.name: path.read_bytes() for path in receipts.glob("*.json")}
    assert set(original) == {"case0.json", "case1.json"}
    loads.clear()
    calls.clear()
    second = run()
    assert second.exit_code == 0, second.output
    assert calls == [] and loads == []
    assert {
        path.name: path.read_bytes() for path in receipts.glob("*.json")
    } == original
