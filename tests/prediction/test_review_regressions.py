"""Artifact ownership and provenance regressions found by independent review."""

import json
from pathlib import Path
import pickle
import runpy
import sys

from click.testing import CliRunner
import numpy as np
import pytest
import torch
from yaml.parser import ParserError

from boltz.data.types import ChainInfo, Record, StructureInfo
from boltz.main import cli, process_inputs
from boltz.prediction import provenance
from boltz.prediction.provenance import Session, prepared_content, ready
from boltz.upstream.output import OutputConflict, record_output
from .test_provenance import setup_session


_MSA_KEY = "a2" * 32


@pytest.mark.parametrize(
    ("slot", "kind", "namespace", "filename"),
    [
        ("1", "templates", "T", "1.npz"),
        (_MSA_KEY, "msa", "M", f"{_MSA_KEY}.npz"),
    ],
)
def test_prepared_artifact_keeps_nested_key(tmp_path, slot, kind, namespace, filename):
    msa_id = f"{slot}_M/{_MSA_KEY}" if kind == "msa" else -1
    chain = ChainInfo(0, "A", 0, -1, msa_id, 1)
    record = Record(slot, StructureInfo(), [chain], [])
    relative = f"processed/{kind}/{slot}_{namespace}/{filename}"
    artifact = tmp_path / relative
    artifact.parent.mkdir(parents=True)
    np.savez(artifact, value=np.array([1]))
    content = prepared_content(tmp_path, record, [relative])
    assert set(content["artifacts"]) == {f"{kind}/<slot>_{namespace}/{filename}"}
    expected_msa = f"_M/{_MSA_KEY}" if kind == "msa" else -1
    assert content["record"]["chains"][0]["msa_id"] == expected_msa


@pytest.mark.parametrize(
    "relative",
    [
        "processed/templates/1_0.npz",
        "processed/msa/1_T/input.npz",
        "processed/structures/1.npz/extra.npz",
        "processed/mols/other.pkl",
        "processed/unexpected/1.npz",
        "processed/records/other.json",
    ],
)
def test_prepared_content_refuses_unexpected_artifact_layout(tmp_path, relative):
    record = Record("1", StructureInfo(), [], [])
    with pytest.raises(OutputConflict, match="unexpected prepared artifact layout"):
        prepared_content(tmp_path, record, [relative])


def test_prepared_content_refuses_unqualified_msa_identifier(tmp_path):
    old_msa_id = "1_0"
    chain = ChainInfo(0, "A", 0, -1, old_msa_id, 1)
    record = Record("1", StructureInfo(), [chain], [])
    with pytest.raises(OutputConflict, match="unexpected prepared MSA identifier"):
        prepared_content(tmp_path, record, [])


@pytest.mark.parametrize("names", [("a", "a_b"), ("a", "a_0")])
@pytest.mark.parametrize("threads", [1, 2])
def test_exact_preparation_ownership_with_prefix_names_and_renamed_msas(
    tmp_path, names, threads
):
    inputs, kwargs = setup_session(tmp_path, names=names, threads=threads)
    for index, path in enumerate(inputs):
        msa = tmp_path / f"renamed-{index}.a3m"
        msa.write_text(">query\nAAA\n>one\nACA\n>two\nAGA\n")
        path.write_text(path.read_text().replace("msa: empty", f"msa: {msa}"))
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        manifest = session.prepare(inputs, process_inputs=process_inputs, kwargs=kwargs)
        assert not session.errors and len(manifest.records) == 2
        assert session.prepared[names[0]] == session.prepared[names[1]]
        assert all("_M/" in r.chains[0].msa_id for r in manifest.records)
        # A later request that removes the other slot still has exactly its own artifacts.
        again = Session(root)

        def forbidden(**_):
            pytest.fail("completed preparation repeated")

        assert (
            len(
                again.prepare(
                    inputs[:1], process_inputs=forbidden, kwargs=kwargs
                ).records
            )
            == 1
        )


@pytest.mark.parametrize("threads", [1, 2])
def test_template_transport_collisions_preserve_explicit_mapping(tmp_path, threads):
    inputs, kwargs = setup_session(tmp_path, names=("a", "a_b"), threads=threads)
    fixture = runpy.run_path(
        str(Path(__file__).parents[1] / "data/parse/test_mmcif_parser.py")
    )
    pdb = fixture["_DIMER_PDB"]
    for path, name, text in zip(
        inputs, ("b_0.pdb", "0.pdb"), (pdb, pdb.replace("0.000", "0.001"))
    ):
        template = tmp_path / name
        template.write_text(text)
        path.write_text(
            f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: A\n      msa: empty\ntemplates:\n  - pdb: {template}\n    chain_id: A\n    template_id: A1\n"
        )
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        records = session.prepare(
            inputs, process_inputs=process_inputs, kwargs=kwargs
        ).records
        assert len(records) == 2 and not session.errors
        for record in records:
            assert all(info.name == "T/0" for info in record.templates)
            with np.load(
                root / "processed/templates" / f"{record.id}_T/0.npz"
            ) as arrays:
                expected = [
                    str(chain["name"])
                    for chain in arrays["chains"]
                    if int(chain["mol_type"]) == 0
                ]
            assert "A1" in expected
            assert [info.template_chain for info in record.templates] == ["A1"]
        assert session.prepared["a"] != session.prepared["a_b"]


def test_unrelated_molecule_cache_changes_do_not_invalidate_preparation(tmp_path):
    inputs, kwargs = setup_session(tmp_path, names=("a",))
    with record_output(tmp_path, "batch") as root:
        first = Session(root)
        first.prepare(inputs, process_inputs=process_inputs, kwargs=kwargs)
        receipt = json.loads(first.receipt("preparation", "a").read_text())
        assert len(receipt["request"]["assets"]["molecules"]) < 100
        unrelated = kwargs["mol_dir"] / "UNUSED.pkl"
        unrelated.write_bytes(b"unrelated asset, not even a molecule pickle")

        def forbidden(**_):
            pytest.fail("unchanged scientific preparation was repeated")

        second = Session(root)
        assert second.prepare(inputs, process_inputs=forbidden, kwargs=kwargs).records
        assert first.prepared == second.prepared
        path = kwargs["mol_dir"] / "ALA.pkl"
        with path.open("rb") as stream:
            molecule = pickle.load(stream)
        molecule.SetProp("test_changed_relevant_asset", "yes")
        with path.open("wb") as stream:
            pickle.dump(molecule, stream)
        changed = Session(root)
        assert not changed.prepare(
            inputs, process_inputs=forbidden, kwargs=kwargs
        ).records
        assert "incompatible preparation" in changed.errors[0]


def test_ready_stage_lookup_parses_each_retained_manifest_once(tmp_path, monkeypatch):
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        for index in range(25):
            stage = session.stage("retained")
            (stage / "artifacts/raw").write_bytes(b"retained")
            ready(
                stage,
                {"phase": "preparation", "input": index},
                audit={"slot": f"old{index}"},
            )
        count = 0
        original = Path.read_text

        def read(path, *args, **kwargs):
            nonlocal count
            count += path.name == "ready.json"
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read)
        for index in range(100):
            assert not session.reuse(
                "structure", f"missing{index}", {"phase": "structure", "seed": 2}
            )
        assert count == 25


def test_native_input_correction_source_is_part_of_prediction_provenance():
    root = Path(provenance.__file__).parents[1]
    assert provenance.sources()["upstream/msa_features.py"] == provenance.digest(
        root / "upstream/msa_features.py"
    )


def test_optional_kernel_code_is_fingerprinted_without_import(tmp_path, monkeypatch):
    package = tmp_path / "controlled_kernel"
    package.mkdir()
    (package / "__init__.py").write_text(
        "raise AssertionError('must not import provider')\n"
    )
    binary = package / "kernel.so"
    binary.write_bytes(b"kernel version one")
    monkeypatch.syspath_prepend(str(tmp_path))
    first = provenance._module_fingerprint(
        "controlled_kernel", "not-an-installed-distribution"
    )
    assert first["importable"] and "controlled_kernel" not in sys.modules
    binary.write_bytes(b"kernel version two")
    provenance._module_fingerprint.cache_clear()
    second = provenance._module_fingerprint(
        "controlled_kernel", "not-an-installed-distribution"
    )
    assert first["sha256"] != second["sha256"]


def test_gpu_host_counts_are_audit_only_and_controls_do_not_query_devices(monkeypatch):
    def forbidden(*_, **__):
        pytest.fail("parent queried CUDA devices")

    for name in ("device_count", "get_device_properties", "is_available"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    initial = torch.cuda.is_initialized()
    monkeypatch.setenv("OMP_NUM_THREADS", "32")
    monkeypatch.setenv("MKL_NUM_THREADS", "32")
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 32)
    first = provenance._runtime_controls("cuda", 32)
    before = provenance.host_controls()
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.setenv("MKL_NUM_THREADS", "16")
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 16)
    assert first == provenance._runtime_controls("cuda", 16)
    assert before != provenance.host_controls()
    assert torch.cuda.is_initialized() == initial


def test_unsupported_record_backend_is_rejected_before_any_work(tmp_path, monkeypatch):
    path = tmp_path / "unparsed.yaml"
    path.touch()
    monkeypatch.setattr(
        "boltz.main.download_boltz2", lambda *_: pytest.fail("download started")
    )
    result = CliRunner().invoke(
        cli,
        [
            "predict",
            str(path),
            "--seed_policy",
            "record-v1",
            "--seed",
            "1",
            "--accelerator",
            "tpu",
        ],
    )
    assert result.exit_code != 0 and "supports only cpu/gpu/mps/xpu" in result.output


def test_partial_canonical_output_is_refused_before_dispatch_and_other_slots_continue(
    tmp_path,
):
    inputs, kwargs = setup_session(tmp_path)
    checkpoint = tmp_path / "synthetic.ckpt"
    checkpoint.write_bytes(b"synthetic identity")
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        records = session.prepare(
            inputs, process_inputs=process_inputs, kwargs=kwargs
        ).records
        directory = root / "predictions/a"
        directory.mkdir(parents=True)
        (directory / "raw_a_model_0.npz").write_bytes(b"partial previous publication")
        pending, context = session.phase(
            records,
            phase="structure",
            checkpoint=checkpoint,
            settings={"seed": 8},
            reporting={},
            runtime_facts={"backend": "cpu"},
        )
        assert [r.id for r in pending.records] == ["b"]
        assert "refusing model dispatch" in session.errors[0]
        # A later output conflict affects only its slot, not later ready successes.
        for record in records:
            stage = Path(context["stage_root"]) / record.id
            path = stage / "artifacts/predictions" / record.id / "raw.npz"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"new result")
        # Exercise collection with both requests, as if an external writer changed
        # a canonical file after admission. Neither old bytes nor successes vanish.
        request = context["requests"]["b"]
        context["requests"]["a"] = request
        context["labels"]["a"] = "a"
        for record in records:
            ready(
                Path(context["stage_root"]) / record.id,
                request,
                audit={"slot": record.id, "reporting": {}},
            )
        (directory / "raw.npz").write_bytes(b"conflict after admission")
        session.collect(context)
        assert (directory / "raw.npz").read_bytes() == b"conflict after admission"
        assert (root / "predictions/b/raw.npz").read_bytes() == b"new result"
        assert any("overwrite" in error for error in session.errors)


def test_changed_kernel_path_is_retained_but_not_published_or_reused(tmp_path):
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        state = provenance.kernel_state()
        request = {
            "phase": "structure",
            "runtime": {"backend": "cuda", "kernel_state": state},
        }
        stage_root = session.stage("structure")
        changed = dict(state)
        changed[next(iter(changed))] = not changed[next(iter(changed))]
        context = {
            "stage_root": str(stage_root),
            "phase": "structure",
            "requests": {"a": request, "b": request},
            "labels": {"a": "a", "b": "b"},
        }
        identities = {}
        for slot, after in (("a", changed), ("b", state)):
            stage = stage_root / slot
            raw = stage / "artifacts/predictions" / slot / "raw.npz"
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"retained controlled output")
            value = ready(
                stage,
                request,
                audit={
                    "slot": slot,
                    "reporting": {},
                    "execution": {"kernel_before": state, "kernel_after": after},
                },
            )
            identities[slot] = value["scientific_sha256"]
        session.collect(context)
        assert "kernel fallback changed" in session.errors[0]
        assert not (root / "predictions/a/raw.npz").exists()
        assert (stage_root / "a/artifacts/predictions/a/raw.npz").exists()
        assert (root / "predictions/b/raw.npz").exists()
        assert identities["a"] != identities["b"]
        fresh = Session(root)
        with pytest.raises(OutputConflict, match="kernel fallback changed"):
            fresh.reuse("structure", "a", request)


def test_skip_bad_inputs_preserves_successful_preparation_and_default_fail_fast(
    tmp_path,
):
    inputs, kwargs = setup_session(tmp_path, names=("a", "bad"))
    inputs[1].write_text("sequences: [malformed yaml")
    with record_output(tmp_path / "skip", "batch") as root:
        session = Session(root)
        manifest = session.prepare(
            inputs,
            process_inputs=process_inputs,
            kwargs={**kwargs, "skip_bad_inputs": True},
        )
        assert [record.id for record in manifest.records] == ["a"]
        assert session.skipped_preparation == ["bad"] and not session.errors
    with record_output(tmp_path / "strict", "batch") as root:
        session = Session(root)
        with pytest.raises(ParserError, match="expected"):
            session.prepare(inputs, process_inputs=process_inputs, kwargs=kwargs)
