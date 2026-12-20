"""Native CLI lifecycle with parsed inputs and real random-weight CPU models."""

import json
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

    def run(extra=(), target=None, omit=()):
        current = list(arguments)
        for name, size in (("--seed", 2), ("--no_kernels", 1)):
            if name in omit:
                offset = current.index(name)
                del current[offset : offset + size]
        if target is not None:
            current[1] = str(target)
        return CliRunner().invoke(cli, [*current, *extra])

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
    from boltz.model.modules import confidencev2

    def unexpected_scoring(*args, **kwargs):
        pytest.fail("ipSAE computed without --write_ipsae")

    monkeypatch.setattr(confidencev2, "compute_ipsae", unexpected_scoring)
    run, _, loads, calls, root = native_run
    result = run()
    assert result.exit_code == 0, result.output
    structure = json.loads(
        (root / ".boltz-record-v1/receipts/structure/case0.json").read_text()
    )
    assert "ipsae" not in structure["audit"]["reporting"]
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
        (("--write_ipsae",), "reporting change cannot be materialized"),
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
def test_boltz1_cli_records_both_slots_and_resumes_without_model(native_run, monkeypatch):
    from boltz.model.modules import confidence

    monkeypatch.setattr(
        confidence, "compute_ipsae", lambda *args, **kwargs: pytest.fail("unexpected ipSAE")
    )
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


STRICT_ARGS = ("--numerical_policy", "strict-v1")


@pytest.fixture
def deterministic_off():
    import warnings

    from boltz.prediction.numerics import _owned_controls

    enabled, warn_only, fill, cudnn_det, benchmark = _owned_controls()
    grad_enabled = torch.is_grad_enabled()
    try:
        torch.use_deterministic_algorithms(False, warn_only=False)
        torch.utils.deterministic.fill_uninitialized_memory = False
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        with warnings.catch_warnings():
            expected = tuple(warnings.filters)
            yield
            assert _owned_controls() == (False, False, False, False, True)
            assert tuple(warnings.filters) == expected
    finally:
        torch.set_grad_enabled(grad_enabled)
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.backends.cudnn.deterministic = cudnn_det
        torch.backends.cudnn.benchmark = benchmark


def guided_capture(monkeypatch, intervention=None):
    from collections import defaultdict

    from torch.utils._python_dispatch import TorchDispatchMode

    from importlib import import_module

    fixtures = import_module(__name__)
    from boltz.main import BoltzSteeringParams

    calls = defaultdict(Counter)
    input_features = {}
    original_model = fixtures.small_model

    def create(boltz2, policy, *, affinity=False):
        from dataclasses import asdict

        from boltz.prediction.numerics import _owned_controls

        model = original_model(boltz2, policy, affinity=affinity)
        phase = policy["phase"]
        original = model.forward
        settings = BoltzSteeringParams()
        settings.fk_steering = True
        settings.physical_guidance_update = True
        settings.contact_guidance_update = not affinity
        settings.num_gd_steps = 1
        model.steering_args = asdict(settings)
        model.structure_module.gamma_min = 0.0
        model.structure_module.alignment_reverse_diff = True

        class Inventory(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                name = str(func)
                if "scatter_reduce" in name:
                    name += ":" + args[4]
                calls[phase][name] += 1
                return func(*args, **(kwargs or {}))

        def forward(feats, *args, **kwargs):
            if _owned_controls()[:3] == (True, False, True):
                assert torch.empty(1).isnan().all()
            slot = feats["record"][0].id
            input_features[(phase, slot)] = {
                name: tensor.detach().clone()
                for name, tensor in feats.items()
                if isinstance(tensor, torch.Tensor)
            }
            if intervention is not None:
                intervention(phase, slot)
            with Inventory():
                outputs = original(feats, *args, **kwargs)
            if intervention is not None:
                intervention(phase, slot, outputs)
            return outputs

        monkeypatch.setattr(model, "forward", forward)
        return model

    monkeypatch.setattr(fixtures, "small_model", create)
    return calls, input_features


@pytest.mark.parametrize("native_run", [("boltz2", 1, False)], indirect=True)
def test_strict_guided_cli_proofs_and_completed_reentry(
    native_run, deterministic_off, monkeypatch, capsys
):
    from boltz.prediction.provenance import key

    run, _, loads, calls, root = native_run
    ops, _ = guided_capture(monkeypatch)
    result = run((*STRICT_ARGS, "--use_potentials"))
    assert result.exit_code == 0, (result.output, result.exception)
    assert loads == ["structure", "affinity"]
    assert calls == [("structure", "case0"), ("affinity", "case0")]
    for phase in ("structure", "affinity"):
        receipt = json.loads(
            next(
                (root / ".boltz-record-v1/receipts" / phase).glob("*.json")
            ).read_text()
        )
        declared = receipt["request"]["runtime"]["numerics"]
        proof = receipt["audit"]["execution"]
        assert receipt["request"]["scientific_identity"] == "strict-runtime-v2"
        assert receipt["execution_proof_sha256"] == key(proof)
        assert declared == proof["numerics_before"] == proof["numerics_after"]
        assert declared["deterministic"] and declared["fill_uninitialized_memory"]
        assert declared["cudnn_deterministic"]
        assert not declared["warn_only"] and not declared["cudnn_benchmark"]
        assert proof["precision"] == "32-true"
        assert ops[phase]["aten.multinomial.default"] >= 2
        assert any("scatter_reduce" in op and op.endswith(":sum") for op in ops[phase])
        assert any("linalg_svd" in op for op in ops[phase])
    with capsys.disabled():
        print(
            "Strict CPU operation inventory:",
            json.dumps(ops, sort_keys=True),
        )
    receipts = root / ".boltz-record-v1/receipts"
    original = {p: p.read_bytes() for p in receipts.rglob("*.json")}
    calls.clear()
    loads.clear()
    result = run((*STRICT_ARGS, "--use_potentials"))
    assert result.exit_code == 0, result.output
    assert calls == [] and loads == []
    import warnings

    with warnings.catch_warnings():
        result = run(("--use_potentials",))
    assert result.exit_code == 1
    assert "incompatible structure identity" in result.output
    assert calls == [] and loads == []
    assert {p: p.read_bytes() for p in receipts.rglob("*.json")} == original


@pytest.mark.parametrize("native_run", [("boltz2", 1, False)], indirect=True)
@pytest.mark.parametrize(
    "violation", ["operation", "warning", "drift", "nonfinite", "nonfinite_rank"]
)
def test_strict_model_failure_refuses_success(
    native_run, deterministic_off, monkeypatch, violation
):
    import json
    import warnings

    run, _, loads, calls, root = native_run

    def fault(phase, slot, outputs=None):
        if outputs is None and violation == "operation":
            torch.zeros(3).put_(torch.tensor([0, 0]), torch.ones(2), accumulate=False)
        if outputs is None and violation == "warning":
            warnings.warn(
                "test op does not have a deterministic implementation", UserWarning
            )
        if outputs is not None and violation == "drift":
            torch.use_deterministic_algorithms(True, warn_only=True)
        if outputs is not None and violation == "nonfinite":
            outputs["sample_atom_coords"][:, 0, :] = torch.nan
        if outputs is not None and violation == "nonfinite_rank":
            outputs["complex_plddt"].fill_(torch.nan)

    guided_capture(monkeypatch, fault)
    extra = ("--write_ipsae",) if violation == "nonfinite_rank" else ()
    result = run((*STRICT_ARGS, "--use_potentials", *extra))
    assert result.exit_code == 1, result.output
    assert calls == [("structure", "case0")] and loads == ["structure"]
    state = root / ".boltz-record-v1"
    assert not list((state / "receipts/structure").glob("*.json"))
    assert not list((root / "predictions").glob("*/pre_affinity_*.npz"))
    if violation == "operation":
        assert isinstance(result.exception, RuntimeError)
        assert "put_" in str(result.exception) and "deterministic" in str(
            result.exception
        )
    elif violation == "warning":
        assert isinstance(result.exception, UserWarning)
        assert "does not have a deterministic implementation" in str(result.exception)
    elif violation == "drift":
        assert "deterministic controls changed" in str(result.exception)
    else:
        assert "structure prediction failed" in result.output
        by_phase = [
            json.loads(p.read_text()) for p in (state / "stages").rglob("ready.json")
        ]
        structure = next(
            stage for stage in by_phase if stage["request"]["phase"] == "structure"
        )
        assert structure["outcome"] == "failed"
        assert structure["audit"]["failure_reason"] == "nonfinite scientific output"


@pytest.mark.parametrize("native_run", [("boltz1", 1, False)], indirect=True)
def test_strict_boltz1_and_cli_early_refusals(native_run, deterministic_off):
    run, _, loads, calls, root = native_run
    for options, reason in (
        (("--seed_policy", "legacy"), "requires --seed_policy record-v1"),
        (("--accelerator", "mps"), "requires CPU or one Linux CUDA device"),
        (("--devices", "2"), "requires CPU or one Linux CUDA device"),
        (("--flash_attn",), "flash attention off"),
        (("--batch_size", "2"), "requires an explicit uint32 seed"),
    ):
        result = run((*STRICT_ARGS, *options))
        assert result.exit_code == 2 and reason in result.output
        assert loads == [] and calls == [] and not root.exists()
    outcome = run(STRICT_ARGS)
    assert outcome.exit_code == 0, (outcome.output, outcome.exception)
    assert loads == ["structure"] and calls == [("structure", "case0")]


@pytest.mark.parametrize("native_run", [("boltz2", 2, False)], indirect=True)
def test_strict_guided_solo_and_worker_cohort(
    native_run, deterministic_off, monkeypatch, tmp_path
):
    import warnings

    from .test_record_integration import (
        TYROSINE_SMILES,
        assert_outputs_equal,
        numerical_outputs,
    )

    run, _, _, _, root = native_run
    inputs = root.parent / "inputs"
    ligand = inputs / "case1.yaml"
    ligand.write_text(ligand.read_text().replace("CCO", f"'{TYROSINE_SMILES}'"))
    _, features = guided_capture(monkeypatch)
    strict_guided = (*STRICT_ARGS, "--use_potentials")
    result = run(strict_guided, target=ligand)
    assert result.exit_code == 0, (result.output, result.exception)
    solo = root.parent / "boltz_results_case1"
    solo_features = dict(features)
    features.clear()
    result = run((*strict_guided, "--num_workers", "2"))
    assert result.exit_code == 0, (result.output, result.exception)
    assert_outputs_equal(
        numerical_outputs(solo / "predictions", "case1"),
        numerical_outputs(root / "predictions", "case1"),
    )
    for phase in ("structure", "affinity"):
        assert features[phase, "case1"].keys() == solo_features[phase, "case1"].keys()
        for name, tensor in features[phase, "case1"].items():
            torch.testing.assert_close(
                tensor,
                solo_features[phase, "case1"][name],
                equal_nan=True,
                rtol=0,
                atol=0,
            )

    features.clear()
    native = tmp_path / "native"
    with warnings.catch_warnings():
        result = run(("--use_potentials", "--out_dir", str(native)), target=ligand)
    assert result.exit_code == 0, (result.output, result.exception)
    native_root = native / "boltz_results_case1"
    for folder, suffix in (
        ("structures", "npz"),
        ("constraints", "npz"),
        ("mols", "pkl"),
    ):
        name = Path("processed") / folder / f"case1.{suffix}"
        assert (solo / name).read_bytes() == (native_root / name).read_bytes()
    for name, tensor in features["structure", "case1"].items():
        torch.testing.assert_close(
            tensor,
            solo_features["structure", "case1"][name],
            equal_nan=True,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("native_run", [("boltz1", 1, False)], indirect=True)
def test_strict_refuses_unsupported_routes_before_downloads(
    native_run,
    deterministic_off,
    monkeypatch,
):
    import sys
    from types import ModuleType

    run, _, loads, calls, root = native_run

    def forbidden_download(*args, **kwargs):
        pytest.fail("strict admission failure reached downloads")

    monkeypatch.setattr("boltz.main.download_boltz1", forbidden_download)

    def refused(options, reason, omit=()):
        outcome = run((*STRICT_ARGS, *options), omit=omit)
        assert outcome.exit_code == 2 and reason in outcome.output
        assert not root.exists() and calls == [] and loads == []

    for args, reason in (
        (("--override",), "and no --override"),
        (("--accelerator", "xpu"), "requires CPU or one Linux CUDA device"),
        (
            ("--accelerator", "gpu", "--devices", "-1"),
            "requires CPU or one Linux CUDA device",
        ),
    ):
        refused(args, reason)
    refused((), "requires an explicit uint32 seed", omit=("--seed",))
    refused(
        (), "requires --seed_policy record-v1, --no_kernels", omit=("--no_kernels",)
    )
    with monkeypatch.context() as env:
        env.setattr(torch.version, "cuda", None)
        refused(("--accelerator", "gpu"), "requires a native Linux CUDA runtime")
    with monkeypatch.context() as env:
        env.setenv("BOLTZ2_OPT", "fast")
        refused((), "requires the native CLI without the Boltz-2 engine")
    with monkeypatch.context() as env:
        env.setitem(sys.modules, "boltz2_opt.phase", ModuleType("boltz2_opt.phase"))
        refused((), "requires the native CLI without the Boltz-2 engine")
    with monkeypatch.context() as env:
        env.setenv("BOLTZ_DENOISER_CACHE", "on")
        refused((), "requires the optional denoiser cache to be off")


@pytest.mark.parametrize(
    "native_run, strict",
    [(("boltz1", 1, False), False), (("boltz2", 1, False), True)],
    indirect=["native_run"],
)
def test_native_ipsae_structure_output_and_reentry(native_run, strict, request):
    if strict:
        request.getfixturevalue("deterministic_off")
    run, _, loads, calls, root = native_run
    if not strict:
        path = root.parent / "inputs/case0.yaml"
        with path.open("a") as stream:
            stream.write("  - protein:\n      id: Other\n      sequence: AAA\n      msa: empty\n")
    args = (
        "--write_ipsae", "--no_write_full_pae", "--write_embeddings",
        "--diffusion_samples", "2",
        *(STRICT_ARGS if strict else ()),
    )
    result = run(args)
    assert result.exit_code == 0, (result.output, result.exception)
    case = root / "predictions/case0"
    assert not list(case.glob("pae_*.npz"))
    assert (case / "embeddings_case0.npz").exists()
    assert len(list(case.glob("confidence_*.json"))) == 2
    for rank in range(2):
        summary = json.loads((case / f"confidence_case0_model_{rank}.json").read_text())
        assert summary["chain_ids"] == {"0": "A", "1": "L" if strict else "Other"}
        symmetric = summary["pair_chains_ipsae"]
        directional = summary["pair_chains_ipsae_directional"]
        assert symmetric["0"]["0"] is symmetric["1"]["1"] is None
        assert directional["0"]["0"] is directional["1"]["1"] is None
        assert 0 <= directional["0"]["1"] <= 1
        expected = directional["0"]["1"]
        if not strict:
            expected = max(expected, directional["1"]["0"])
        assert symmetric["0"]["1"] == symmetric["1"]["0"] == expected
    receipts = root / ".boltz-record-v1/receipts"
    structure = json.loads((receipts / "structure/case0.json").read_text())
    assert (
        structure["audit"]["reporting"]["ipsae"]
        == "ipsae2-v0.1.13-boltz-frame-mask-all-pairs"
    )
    if strict:
        (affinity_path,) = (receipts / "affinity").glob("*.json")
        affinity = json.loads(affinity_path.read_text())
        assert "ipsae" not in affinity["audit"]["reporting"]
        assert structure["request"]["scientific_identity"] == "strict-runtime-v2"

    calls.clear()
    loads.clear()
    reentry = run(args)
    assert reentry.exit_code == 0, reentry.output
    assert not calls and not loads


@pytest.mark.parametrize("native_run", [("boltz2", 1, False)], indirect=True)
@pytest.mark.parametrize("strict", [False, True])
def test_nonfinite_ipsae_ligand_aborts_before_writer(
    native_run, strict, request, monkeypatch
):
    from boltz.data import const
    from boltz.model.modules import confidencev2

    run, _, loads, calls, root = native_run
    if strict:
        request.getfixturevalue("deterministic_off")
    original = confidencev2.compute_ipsae

    def corrupt_ligand_pae(pae, feats, multiplicity, **kwargs):
        ligand = feats["mol_type"][0] == const.chain_type_ids["NONPOLYMER"]
        pae = pae.clone()
        pae[:, :, ligand] = torch.nan
        return original(pae, feats, multiplicity, **kwargs)

    monkeypatch.setattr(confidencev2, "compute_ipsae", corrupt_ligand_pae)
    result = run(("--write_ipsae", *(STRICT_ARGS if strict else ())))
    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert "Nonfinite ligand/ion PAE" in str(result.exception)
    assert loads == ["structure"]
    assert calls == [("structure", "case0")]
    state = root / ".boltz-record-v1"
    assert not list((state / "receipts/structure").glob("*.json"))
    assert not list((state / "stages").glob("structure-*/ready.json"))


@pytest.mark.parametrize("native_run", [("boltz2", 2, False)], indirect=True)
def test_record_v1_confidence_oom_leaves_failed_stage_and_completes_sibling(
    native_run, monkeypatch
):
    from boltz.model.modules import confidencev2

    run, _, loads, calls, root = native_run
    original = confidencev2.compute_ptms

    def fail_first_record(*args, **kwargs):
        if calls[-1] == ("structure", "case0"):
            raise RuntimeError("CPU out of memory: synthetic pTM")
        return original(*args, **kwargs)

    monkeypatch.setattr(confidencev2, "compute_ptms", fail_first_record)
    result = run()
    assert result.exit_code == 1, result.output
    warning = (
        "| WARNING: ran out of memory, skipping batch: CPU out of memory: synthetic pTM"
    )
    assert warning in result.output.splitlines()
    assert "case0: structure prediction failed" in result.output
    assert loads == ["structure", "affinity"]
    assert calls == [
        ("structure", "case0"),
        ("structure", "case1"),
        ("affinity", "case1"),
    ]
    state = root / ".boltz-record-v1"
    assert not (root / "predictions/case0").exists()
    assert not (state / "receipts/structure/case0.json").exists()
    assert (state / "receipts/structure/case1.json").is_file()
    assert (root / "predictions/case1/confidence_case1_model_0.json").is_file()
    (marker,) = (state / "stages").glob("structure-*/case0-*/ready.json")
    stage = json.loads(marker.read_text())
    assert stage["outcome"] == "failed"
    assert not stage["artifacts"]


@pytest.mark.parametrize("native_run", [("boltz2", 3, False)], indirect=True)
def test_strict_confidence_error_aborts_with_successful_stage_intact(
    native_run, deterministic_off, monkeypatch
):
    from boltz.model.modules import confidencev2
    from boltz.prediction.provenance import key

    run, _, loads, calls, root = native_run
    original = confidencev2.compute_frame_pred
    failure = RuntimeError("synthetic strict frame error")

    def fail_second_record(*args, **kwargs):
        if calls[-1] == ("structure", "case1"):
            raise failure
        return original(*args, **kwargs)

    monkeypatch.setattr(confidencev2, "compute_frame_pred", fail_second_record)
    result = run((*STRICT_ARGS, "--write_ipsae"))
    assert result.exit_code == 1
    assert result.exception is failure
    assert loads == ["structure"]
    assert calls == [("structure", "case0"), ("structure", "case1")]
    state = root / ".boltz-record-v1"
    assert not list((root / "predictions").glob("*/confidence_*.json"))
    assert not list((state / "receipts/structure").glob("*.json"))
    (marker,) = (state / "stages").glob("structure-*/*/ready.json")
    stage = json.loads(marker.read_text())
    assert stage["outcome"] == "complete"
    assert "predictions/case0/confidence_case0_model_0.json" in stage["artifacts"]
    assert stage["request"]["scientific_identity"] == "strict-runtime-v2"
    assert stage["execution_proof_sha256"] == key(stage["audit"]["execution"])


@pytest.mark.parametrize("native_run", [("boltz2", 1, False)], indirect=True)
def test_affinity_confidence_error_preserves_published_structure(native_run, monkeypatch):
    from boltz.model.modules import confidencev2

    run, _, loads, calls, root = native_run
    original = confidencev2.compute_ptms
    failure = ValueError("synthetic affinity pTM error")

    def fail_affinity(*args, **kwargs):
        if calls[-1][0] == "affinity":
            raise failure
        return original(*args, **kwargs)

    monkeypatch.setattr(confidencev2, "compute_ptms", fail_affinity)
    result = run()
    assert result.exit_code == 1
    assert result.exception is failure
    assert loads == ["structure", "affinity"]
    assert calls == [("structure", "case0"), ("affinity", "case0")]
    state = root / ".boltz-record-v1"
    assert (state / "receipts/structure/case0.json").is_file()
    assert (root / "predictions/case0/confidence_case0_model_0.json").is_file()
    assert not (root / "predictions/case0/affinity_case0.json").exists()
    assert not list((state / "stages").glob("affinity-*/*/ready.json"))
    assert not list((state / "receipts/affinity").glob("*.json"))
