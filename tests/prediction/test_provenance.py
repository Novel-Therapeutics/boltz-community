"""Artifact lifecycle sequences with real parsing and private worker stages."""

import shutil
from pathlib import Path

import pytest

from boltz.main import process_inputs
from boltz.prediction.provenance import (
    Session,
    inventory,
    output_slot,
    publish,
    ready,
    verified,
)
from boltz.upstream.output import (
    OutputConflict,
    RECORD_MARKER,
    record_output,
    prepare_native_output,
    reserve_engine_output,
)
from .test_record_integration import synthetic_assets


def setup_session(root, *, threads=1, names=("a", "b")):
    ccd, mols = synthetic_assets(root / "assets")
    kwargs = dict(
        ccd_path=ccd,
        mol_dir=mols,
        msa_server_url="unused",
        msa_pairing_strategy="greedy",
        boltz2=True,
        max_msa_seqs=8192,
        use_msa_server=False,
        preprocessing_threads=threads,
        skip_bad_inputs=False,
    )
    inputs = []
    for name in names:
        path = root / (name + ".yaml")
        path.write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: AAA\n      msa: empty\n  - ligand:\n      id: L\n      smiles: CCO\nproperties:\n  - affinity:\n      binder: L\n"
        )
        inputs.append(path)
    return inputs, kwargs


@pytest.mark.parametrize("threads", [1, 2])
def test_preparation_receipts_ignore_slot_names_and_resume_without_parsing(
    tmp_path, threads
):
    inputs, kwargs = setup_session(tmp_path, threads=threads)
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        manifest = session.prepare(
            inputs[::-1], process_inputs=process_inputs, kwargs=kwargs
        )
        assert [record.id for record in manifest.records] == ["a", "b"]
        assert session.errors == []
        assert session.prepared["a"] == session.prepared["b"]
        canonical = inventory(root / "processed")

        def forbidden(**_):
            pytest.fail("completed preparation was repeated")

        fresh = Session(root)
        fresh.prepare(inputs[:1], process_inputs=forbidden, kwargs=kwargs)
        assert fresh.prepared == {"a": session.prepared["a"]}
        # Only the current manifest changes; removed slots retain their artifacts.
        assert (
            inventory(root / "processed")["records/b.json"]
            == canonical["records/b.json"]
        )
        inputs[0].write_text(inputs[0].read_text().replace("AAA", "AAAA"))
        mismatch = Session(root)
        assert not mismatch.prepare(
            inputs[:1], process_inputs=forbidden, kwargs=kwargs
        ).records
        assert "incompatible preparation" in mismatch.errors[0]


def test_ready_stage_reconciles_interrupted_publication_without_reexecution(tmp_path):
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        stage = session.stage("structure") / "a-private"
        artifacts = stage / "artifacts" / "predictions" / "a"
        artifacts.mkdir(parents=True)
        (artifacts / "one.npz").write_bytes(b"raw result")
        (artifacts / "two.json").write_text('{"score": 1}')
        request = {"phase": "structure", "seed": 19}
        ready(stage, request, audit={"slot": "a", "reporting": {}})
        # Crash after the first canonical file but before the completion receipt.
        partial = root / "predictions" / "a"
        partial.mkdir(parents=True)
        shutil.copyfile(artifacts / "one.npz", partial / "one.npz")
        assert session.reuse("structure", "a", request)
        assert session.reuse("structure", "a", request)
        assert inventory(partial) == inventory(artifacts)
        assert verified(stage)["artifacts"]
        (partial / "one.npz").write_bytes(b"tamper")
        with pytest.raises(OutputConflict, match="artifact changed"):
            session.reuse("structure", "a", request)


def test_partial_failed_and_other_slot_stages_are_not_complete(tmp_path):
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        request = {"phase": "structure"}
        partial = session.stage("partial")
        (partial / "artifacts" / "incomplete").write_text("partial")
        failed = session.stage("failed")
        ready(failed, request, outcome="failed", audit={"slot": "a"})
        other = session.stage("other")
        (other / "artifacts" / "raw").write_text("complete other slot")
        ready(other, request, audit={"slot": "b"})
        assert not session.reuse("structure", "a", request)
        assert partial.exists() and failed.exists() and other.exists()


def test_verified_stage_tamper_and_conflicting_publication_are_refused(tmp_path):
    stage = tmp_path / "stage"
    (stage / "artifacts").mkdir(parents=True)
    (stage / "artifacts" / "raw").write_text("one")
    ready(stage, {"seed": 4})
    root = tmp_path / "canonical"
    root.mkdir()
    (root / "raw").write_text("another")
    with pytest.raises(OutputConflict, match="overwrite"):
        publish(stage, root, root / "receipt", {"seed": 4})
    (stage / "artifacts" / "raw").write_text("tampered")
    with pytest.raises(OutputConflict, match="Staged artifacts changed"):
        verified(stage)


def test_legacy_engine_and_record_admission_keep_separate_ownership(tmp_path):
    legacy = prepare_native_output(tmp_path, "legacy")
    assert list(legacy.iterdir()) == []
    assert list(tmp_path.glob("*.lock")) == []
    with record_output(tmp_path, "new") as root:
        assert (root / RECORD_MARKER).is_dir()
        with pytest.raises(OutputConflict):
            prepare_native_output(tmp_path, "new")
        # Different stems share an out_dir without sharing ownership.
        prepare_native_output(tmp_path, "unrelated")
        with pytest.raises(OutputConflict):
            reserve_engine_output(tmp_path, "off")
    with pytest.raises(OutputConflict, match="no record-v1 marker"):
        with record_output(tmp_path, "legacy"):
            pytest.fail("admitted legacy state")
    # A relocated canonical result has no live lock file, but remains marked.
    clone = tmp_path / "clone"
    shutil.copytree(root, clone / root.name)
    with pytest.raises(OutputConflict, match="record-v1"):
        prepare_native_output(clone, "new")


def test_unsupported_locking_preserves_legacy_and_refuses_record(tmp_path, monkeypatch):
    def unsupported(*args, **kwargs):
        raise OSError("unsupported filesystem")

    monkeypatch.setattr("boltz.upstream.output._lock", unsupported)
    with pytest.raises(OutputConflict, match="Cannot acquire"):
        with record_output(tmp_path, "a"):
            pass
    assert prepare_native_output(tmp_path, "a").is_dir()


def test_engine_can_reserve_root_with_only_an_abandoned_admission_file(tmp_path):
    (tmp_path / ".boltz-record-v1-abandoned.lock").write_bytes(b"\0")
    reserve_engine_output(tmp_path, "off")
    with pytest.raises(OutputConflict, match="boltz2-opt"):
        with record_output(tmp_path, "another"):
            pass


def test_preparation_only_and_same_request_copy_recipes(tmp_path):
    inputs, kwargs = setup_session(tmp_path, names=("a",))
    checkpoint = tmp_path / "checkpoint-identity"
    checkpoint.write_bytes(b"synthetic model")
    with record_output(tmp_path / "original", "batch") as original:
        session = Session(original)
        manifest = session.prepare(inputs, process_inputs=process_inputs, kwargs=kwargs)
        pending, context = session.phase(
            manifest.records,
            phase="structure",
            checkpoint=checkpoint,
            settings={"seed": 1},
            reporting={},
            runtime_facts={"backend": "cpu"},
        )
        stage = Path(context["stage_root"]) / "a-ready"
        path = stage / "artifacts/predictions/a/raw.npz"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"immutable raw prediction")
        ready(stage, context["requests"]["a"], audit={"slot": "a", "reporting": {}})
        session.collect(context)
        assert not session.errors
    prep = tmp_path / "changed/boltz_results_batch"
    shutil.copytree(original / "processed", prep / "processed")
    shutil.copytree(
        original / RECORD_MARKER / "receipts/preparation",
        prep / RECORD_MARKER / "receipts/preparation",
    )
    if (original / "msa").exists():
        shutil.copytree(original / "msa", prep / "msa")

    def forbidden(**_):
        pytest.fail("copied preparation repeated parsing or MSA work")

    with record_output(prep.parent, "batch") as root:
        copied = Session(root)
        manifest = copied.prepare(inputs, process_inputs=forbidden, kwargs=kwargs)
        pending, _ = copied.phase(
            manifest.records,
            phase="structure",
            checkpoint=checkpoint,
            settings={"seed": 2},
            reporting={},
            runtime_facts={"backend": "cpu"},
        )
        assert len(pending.records) == 1
    relocated = tmp_path / "relocated/boltz_results_batch"
    shutil.copytree(original, relocated, ignore=shutil.ignore_patterns("stages"))
    with record_output(relocated.parent, "batch") as root:
        copied = Session(root)
        manifest = copied.prepare(inputs, process_inputs=forbidden, kwargs=kwargs)
        pending, _ = copied.phase(
            manifest.records,
            phase="structure",
            checkpoint=checkpoint,
            settings={"seed": 1},
            reporting={},
            runtime_facts={"backend": "cpu"},
        )
        assert not pending.records and not copied.errors


def test_affinity_receipt_slot_includes_parent_structure_identity():
    from types import SimpleNamespace

    # Existing affinity filenames are scoped by predictions/<record.id>/.
    # An expanded binder of "a" and an ordinary input "a_L" can share a suffix.
    expanded = SimpleNamespace(id="a", affinity=SimpleNamespace(output_id="a_L"))
    single = SimpleNamespace(id="a_L", affinity=SimpleNamespace(output_id=None))
    assert output_slot(expanded, "affinity") != output_slot(single, "affinity")
