"""Real fork/spawn orphan workers may finish only inside their private stages."""

import json
import multiprocessing
import os
from pathlib import Path
import signal
import time

import pytest

from boltz.prediction import provenance
from boltz.prediction.provenance import Session, atomic_json, runtime, verified
from boltz.prediction.seeding import AUDIT_KEY, configuration
from boltz.upstream.output import OutputConflict, record_output
from .test_record_integration import parsed_inputs


def _wait_file(path, timeout=30):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(str(path))
        time.sleep(0.02)


def _private_writer(prepared, result, context, gate, done):
    import torch
    from boltz.data.types import Record, Structure
    from boltz.data.write.writer import BoltzWriter

    _wait_file(gate)
    record = Record.load(prepared / "processed/records/a.json")
    structure = Structure.load(prepared / "processed/structures/a.npz")
    writer = BoltzWriter(
        prepared / "processed/structures",
        result / "predictions",
        record_context=context,
    )
    writer.write_on_batch_end(
        None,
        None,
        {
            "exception": False,
            AUDIT_KEY: {"kernel_before": {}, "kernel_after": {}},
            "coords": torch.tensor(structure.atoms["coords"]).unsqueeze(0),
            "masks": torch.ones(1, len(structure.atoms)),
        },
        [],
        {"record": [record]},
        0,
        0,
    )
    done.touch()


def _private_preparation(job, gate, done):
    _wait_file(gate)
    assert provenance._prepare_job(job) == job[2]
    done.touch()


def _capture_preparation_job(session, assets):
    from boltz.main import process_inputs

    class DispatchReached(Exception):
        pass

    captured = []

    def capture(job):
        captured.append(job)
        raise DispatchReached

    kwargs = {
        "ccd_path": assets / "ccd.pkl",
        "mol_dir": assets / "mols",
        "msa_server_url": "unused",
        "msa_pairing_strategy": "greedy",
        "max_msa_seqs": 8192,
        "boltz2": False,
        "use_msa_server": False,
        "preprocessing_threads": 1,
        "skip_bad_inputs": False,
    }
    # Capture the actual dispatch tuple before a worker writes anything.
    from unittest.mock import patch

    with patch.object(provenance, "_prepare_job", capture):
        try:
            session.prepare(
                [assets / "a.yaml"], process_inputs=process_inputs, kwargs=kwargs
            )
        except DispatchReached:
            return captured[0]
    raise AssertionError("Session.prepare did not dispatch the test input")


def _coordinator(root, prepared, method, kind, info, gate, done):
    from boltz.data.types import Record

    with record_output(root, "isolated") as result:
        session = Session(result)
        if kind == "preparation":
            job = _capture_preparation_job(session, prepared.parent)
            stage = job[2]
            target, args = _private_preparation, (job, gate, done)
        else:
            record = Record.load(prepared / "processed/records/a.json")
            checkpoint = prepared.parent / "identity"
            checkpoint.write_bytes(b"synthetic identity only")
            session.prepared[record.id] = "test-structure"
            session.host_threads = 1
            _, context = session.phase(
                [record],
                phase="structure",
                checkpoint=checkpoint,
                settings={"record_seed": configuration(17, 1)},
                reporting={},
                runtime_facts=runtime("cpu", 1),
            )
            stage = Path(context["stage_root"])
            target, args = _private_writer, (prepared, result, context, gate, done)
        child = multiprocessing.get_context(method).Process(target=target, args=args)
        child.start()
        atomic_json(info, {"child": child.pid, "stage": str(stage)})
        child.join()


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGKILL/flock lifecycle")
@pytest.mark.parametrize("method", ["spawn", "fork"])
@pytest.mark.parametrize("kind", ["preparation", "writer"])
def test_orphaned_real_workers_cannot_publish_canonical_outputs(tmp_path, method, kind):
    prepared, _, _ = parsed_inputs(tmp_path / "fixtures", boltz2=False, names=("a",))
    root = tmp_path / "results"
    info, gate, done = [tmp_path / name for name in ("info.json", "gate", "done")]
    parent = multiprocessing.get_context("spawn").Process(
        target=_coordinator, args=(root, prepared, method, kind, info, gate, done)
    )
    parent.start()
    child = None
    try:
        _wait_file(info)
        state = json.loads(info.read_text())
        child = state["child"]
        os.kill(parent.pid, signal.SIGKILL)
        parent.join(10)
        assert parent.exitcode == -signal.SIGKILL
        result = root / "boltz_results_isolated"
        if method == "fork":
            # A fork inherited the open flock description; exclusion must last
            # until it exits even though its coordinator has been killed.
            with pytest.raises(OutputConflict, match="Cannot acquire"):
                with record_output(root, "isolated"):
                    pass
            gate.touch()
            _wait_file(done)
        else:
            # Spawn does not inherit admission. A replacement coordinator can
            # run while the old child finishes, but cannot be corrupted by it.
            with record_output(root, "isolated"):
                gate.touch()
                _wait_file(done)
                assert not (result / "processed").exists()
                assert not list((result / "predictions").rglob("*"))
        deadline = time.monotonic() + 10
        while True:
            try:
                with record_output(root, "isolated"):
                    break
            except OutputConflict:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
        assert not (result / "processed").exists()
        assert not list((result / "predictions").rglob("*"))
        stages = list(Path(state["stage"]).rglob("ready.json"))
        assert len(stages) == 1
        receipt = verified(stages[0].parent)
        assert receipt["outcome"] == "complete" and receipt["audit"]["slot"] == "a"
        assert receipt["request"]["phase"] == (
            "preparation" if kind == "preparation" else "structure"
        )
    finally:
        if parent.is_alive():
            parent.terminate()
            parent.join(10)
        gate.touch()
        if child is not None and not done.exists():
            try:
                os.kill(child, signal.SIGTERM)
            except ProcessLookupError:
                pass
