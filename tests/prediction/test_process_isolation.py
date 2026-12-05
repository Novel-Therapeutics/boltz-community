"""Real fork/spawn orphan workers may finish only inside their private stages."""

import json
import multiprocessing
import os
from pathlib import Path
import signal
import time

import pytest

from boltz.prediction.provenance import Session, atomic_json, ready
from boltz.upstream.output import OutputConflict, record_output
from .test_record_integration import parsed_inputs


def _wait_file(path, timeout=30):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(str(path))
        time.sleep(0.02)


def _private_writer(prepared, stage, gate, done):
    import torch
    from boltz.data.types import Record, Structure
    from boltz.data.write.writer import BoltzWriter

    _wait_file(gate)
    record = Record.load(prepared / "processed/records/a.json")
    structure = Structure.load(prepared / "processed/structures/a.npz")
    writer = BoltzWriter(
        prepared / "processed/structures",
        stage / "artifacts",
        record_context={
            "stage_root": str(stage),
            "requests": {"a": {"phase": "structure"}},
            "phase": "structure",
            "reporting": {},
            "host_threads": 1,
        },
    )
    writer.write_on_batch_end(
        None,
        None,
        {
            "exception": False,
            "coords": torch.tensor(structure.atoms["coords"]).unsqueeze(0),
            "masks": torch.ones(1, len(structure.atoms)),
        },
        [],
        {"record": [record]},
        0,
        0,
    )
    done.touch()


def _private_preparation(prepared, stage, gate, done):
    from boltz.main import process_inputs
    from boltz.prediction.seeding import EMBEDDING_SEED

    _wait_file(gate)
    process_inputs(
        data=[prepared.parent / "a.yaml"],
        out_dir=stage / "artifacts",
        ccd_path=prepared.parent / "ccd.pkl",
        mol_dir=prepared.parent / "mols",
        msa_server_url="unused",
        msa_pairing_strategy="greedy",
        embedding_seed=EMBEDDING_SEED,
    )
    ready(stage, {"phase": "preparation"})
    done.touch()


def _coordinator(root, prepared, method, kind, info, gate, done):
    with record_output(root, "isolated") as result:
        stage = Session(result).stage(kind)
        target = _private_preparation if kind == "preparation" else _private_writer
        child = multiprocessing.get_context(method).Process(
            target=target, args=(prepared, stage, gate, done)
        )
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
                assert not (result / "predictions").exists()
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
        assert not (result / "predictions").exists()
        assert list(Path(state["stage"]).rglob("ready.json"))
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
