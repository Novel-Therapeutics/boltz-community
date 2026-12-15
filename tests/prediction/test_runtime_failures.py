"""CPU fault injection through real loaders/models/writers and spawn probes."""

import json
import multiprocessing
import os
from pathlib import Path

import pytest
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.strategies import DDPStrategy
import torch

from boltz.data.write.writer import BoltzWriter
from boltz.prediction import provenance
from boltz.prediction.provenance import Session, runtime
from boltz.prediction.seeding import configuration
from boltz.upstream.output import record_output
from .test_record_integration import (
    parsed_inputs,
    small_model,
    data_module,
    predict,
    run_owned_distributed,
)


@pytest.fixture(autouse=True)
def numerical_controls():
    previous = torch.get_num_threads(), torch.get_float32_matmul_precision()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_num_threads(previous[0])
    torch.set_float32_matmul_precision(previous[1])


def _phase(session, records, checkpoint, policy):
    session.host_threads = 1
    session.prepared = {record.id: "controlled-synthetic-input" for record in records}
    return session.phase(
        records,
        phase="structure",
        checkpoint=checkpoint,
        settings={"record_seed": policy},
        reporting={},
        runtime_facts=runtime("cpu", 1),
    )


def _bad_model_batch(module, args):
    batch = args[0]
    if batch["record"][0].id in {"b", "e"}:
        # A genuine shape error in the real atom encoder's linear operation.
        changed = dict(batch)
        changed["ref_pos"] = batch["ref_pos"][..., :2]
        return (changed, *args[1:])
    return None


@pytest.mark.parametrize("kind", ["feature", "model", "writer"])
def test_genuine_exceptions_fail_fast_and_next_invocation_reuses_ready_output(
    tmp_path, monkeypatch, kind
):
    prepared, mols, manifest = parsed_inputs(tmp_path, boltz2=True, names=("a", "b"))
    checkpoint = tmp_path / "random-model.identity"
    checkpoint.write_bytes(b"controlled CPU model")
    policy = configuration(61, 1)
    model = small_model(True, policy)
    with record_output(tmp_path, "result") as root:
        session = Session(root)
        pending, context = _phase(session, manifest.records, checkpoint, policy)
        damaged = prepared / "processed/structures/b.npz"
        original_bytes = damaged.read_bytes()
        hook = None
        with monkeypatch.context() as fault:
            if kind == "feature":
                damaged.write_bytes(b"not an NPZ structure")
            elif kind == "model":
                hook = model.register_forward_pre_hook(_bad_model_batch)
            else:
                open_file = Path.open
                blocker = tmp_path / "disk-obstacle"
                blocker.mkdir()

                def fail_writer(path, mode="r", *args, **kwargs):
                    if "/b-" in str(path) and path.suffix == ".cif" and "w" in mode:
                        return open_file(blocker, mode, *args, **kwargs)
                    return open_file(path, mode, *args, **kwargs)

                fault.setattr(Path, "open", fail_writer)
            try:
                with pytest.raises(Exception) as caught:
                    predict(
                        model,
                        data_module(
                            prepared, mols, pending.records, policy, boltz2=True
                        ),
                        root / "predictions",
                        boltz2=True,
                        context=context,
                    )
                assert "out of memory" not in str(caught.value).lower()
                if kind == "model":
                    assert isinstance(caught.value, RuntimeError)
                    assert any(
                        word in str(caught.value).lower()
                        for word in ("shape", "size", "mat1")
                    )
                elif kind == "writer":
                    assert isinstance(caught.value, IsADirectoryError)
                else:
                    assert any(
                        word in str(caught.value).lower()
                        for word in ("pickle", "npz", "load")
                    )
                assert torch.get_num_threads() == 1
            finally:
                damaged.write_bytes(original_bytes)
                if hook is not None:
                    hook.remove()
        ready = list(Path(context["stage_root"]).glob("*/ready.json"))
        assert len(ready) == 1
        assert json.loads(ready[0].read_text())["audit"]["slot"] == "a"
        assert not list((root / "predictions").glob("*/*.cif"))
        assert not session.receipt("structure", "a").exists()
        # Re-entry after worker joins: only b executes; a is promoted from its
        # verified ready stage without a repeated model call.
        resumed = Session(root)
        pending, context = _phase(resumed, manifest.records, checkpoint, policy)
        assert [record.id for record in pending.records] == ["b"]
        assert resumed.receipt("structure", "a").exists()
        predict(
            model,
            data_module(prepared, mols, pending.records, policy, boltz2=True),
            root / "predictions",
            boltz2=True,
            context=context,
        )
        resumed.collect(context)
        assert not resumed.errors and resumed.receipt("structure", "b").exists()


def _ddp_case(kind, *paths):
    prepared, mols, root, checkpoint = map(Path, paths)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    from boltz.data.types import Record

    records = [
        Record.load(prepared / "processed/records" / f"{name}.json") for name in "abcde"
    ]
    with record_output(root, "ddp") as result:
        session = Session(result)
        policy = configuration(63, 1)
        pending, context = _phase(session, records, checkpoint, policy)
        model = small_model(True, policy)

        def observe(module, args):
            name = args[0]["record"][0].id
            (root / f"model-{name}-{module.global_rank}").write_text(
                str(torch.get_num_threads())
            )
            if kind == "model-error" and name == "e":
                batch = dict(args[0])
                batch["ref_pos"] = batch["ref_pos"][..., :2]
                return (batch, *args[1:])
            return None

        model.register_forward_pre_hook(observe)

        class ChangedRuntime(Callback):
            def on_predict_start(self, trainer, module):
                if kind == "runtime-mismatch" and trainer.global_rank == 1:
                    torch.set_float32_matmul_precision("medium")
                if kind == "clean-unset-omp":
                    launcher_threads = torch.get_num_threads()
                    # Keep the probe sensitive on runners where Lightning
                    # already picked one thread for the rank.
                    if launcher_threads == 1:
                        torch.set_num_threads(2)
                    (root / f"outside-{trainer.global_rank}").write_text(
                        f"{launcher_threads},{torch.get_num_threads()}"
                    )

            def on_predict_end(self, trainer, module):
                if kind == "clean-unset-omp":
                    (root / f"after-{trainer.global_rank}").write_text(
                        str(torch.get_num_threads())
                    )

        writer = BoltzWriter(
            prepared / "processed/structures",
            result / "predictions",
            boltz2=True,
            record_context=context,
        )
        trainer = Trainer(
            accelerator="cpu",
            devices=2,
            strategy=DDPStrategy(start_method="fork", process_group_backend="gloo"),
            callbacks=[ChangedRuntime(), writer],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.predict(
            model,
            datamodule=data_module(
                prepared, mols, pending.records, policy, boltz2=True
            ),
            return_predictions=False,
        )
        if kind == "clean-unset-omp":
            session.collect(context)
            assert not session.errors and len(session.eligible_structures) == 5
            identities = {
                json.loads(session.receipt("structure", record.id).read_text())[
                    "scientific_sha256"
                ]
                for record in records
            }
            assert len(identities) == 1


@pytest.mark.skipif(os.name == "nt", reason="bounded local Gloo/fork fault probe")
@pytest.mark.parametrize("kind", ["model-error", "runtime-mismatch", "clean-unset-omp"])
def test_two_rank_genuine_error_and_runtime_refusal_are_fail_fast(tmp_path, kind):
    prepared, mols, _ = parsed_inputs(
        tmp_path / "fixtures", boltz2=True, names=tuple("abcde")
    )
    root = tmp_path / "results"
    root.mkdir()
    checkpoint = tmp_path / "random-model.identity"
    checkpoint.write_bytes(b"controlled CPU model")
    status, output = run_owned_distributed(
        __name__,
        "_ddp_case",
        kind,
        prepared,
        mols,
        root,
        checkpoint,
        unset_omp=kind == "clean-unset-omp",
    )
    result = root / "boltz_results_ddp"
    if kind == "clean-unset-omp":
        assert status == 0, output
        assert len(list((result / "predictions").glob("*/raw_*_model_0.npz"))) == 5
        for rank in (0, 1):
            inside = list(root.glob(f"model-*-{rank}"))
            assert inside and {int(path.read_text()) for path in inside} == {1}
            launcher, outside = map(
                int, (root / f"outside-{rank}").read_text().split(",")
            )
            assert launcher >= 1 and outside > 1
            assert int((root / f"after-{rank}").read_text()) == outside
        return
    assert status != 0, output
    assert not list((result / "predictions").glob("*/*.cif"))
    if kind == "runtime-mismatch":
        assert "Prediction rank runtime differs" in output
        assert not list(root.glob("model-*"))
    else:
        assert "size" in output.lower() or "shape" in output.lower(), output
        assert list((result / ".boltz-record-v1/stages").rglob("ready.json"))


def _controlled_probe(connection, backend, threads, devices):
    # Real spawn and real _runtime_child device-selection/IPC logic, with
    # controlled hardware facts. This performs no accelerator initialisation.
    torch.cuda.device_count = lambda: 4
    provenance.runtime = lambda kind, count, indices: {
        "backend": "cuda",
        "probe_pid": os.getpid(),
        "selected": indices,
    }
    provenance._runtime_child(connection, backend, threads, devices)


@pytest.mark.parametrize(
    "devices,selected,count", [(-1, [0, 1, 2, 3], 4), ([1, 3], [1, 3], [1, 3])]
)
def test_spawn_probe_resolves_devices_and_preserves_parent_controls_without_cuda_init(
    monkeypatch, devices, selected, count
):
    context = multiprocessing.get_context("spawn")

    class ControlledContext:
        Pipe = context.Pipe

        def Process(self, *, target, args):
            assert target is provenance._runtime_child
            return context.Process(target=_controlled_probe, args=args)

    controlled = ControlledContext()
    monkeypatch.setattr(
        provenance.multiprocessing, "get_context", lambda kind: controlled
    )

    def forbidden(*args, **kwargs):
        pytest.fail("coordinator interrogated CUDA")

    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    monkeypatch.setattr(torch.cuda, "get_device_properties", forbidden)
    initial = torch.cuda.is_initialized()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        facts, resolved = provenance.inspect_runtime("gpu", 1, devices)
    finally:
        torch.set_default_dtype(previous)
    assert resolved == count and facts["selected"] == selected
    assert facts["probe_pid"] != os.getpid()
    assert facts["default_dtype"] == "torch.float64"
    assert torch.cuda.is_initialized() == initial


def _controlled_strict_probe(connection, backend, threads, devices, numerical_policy):
    from boltz.prediction import numerics

    def admit_cuda_without_hardware():
        numerics._cuda_admission = (os.getpid(), numerics._cuda_environment())

    def count():
        numerics.verify_owner("cuda")
        return 4

    def runtime(kind, _threads, indices, policy):
        assert kind == "gpu" and policy == "strict-v1"
        numerics.verify_owner("cuda")
        assert torch.empty(1).isnan().all()
        index = indices[0]
        return {
            "backend": "cuda",
            "probe_pid": os.getpid(),
            "selected": indices,
            "probe_control": index != 2,
            "numerics": {
                "policy": "strict-v1",
                "effective": index != 1,
                "providers": {"libcublas.so.13": "wrong" if index == 3 else "fixture"},
            },
        }

    numerics._admit_cuda = admit_cuda_without_hardware
    torch.cuda.device_count = count
    provenance.runtime = runtime
    provenance._runtime_child(connection, backend, threads, devices, numerical_policy)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_strict_spawn_compares_effective_controls_and_cuda_provider_set(
    monkeypatch, index
):
    from boltz.prediction import numerics

    context = multiprocessing.get_context("spawn")

    class ControlledContext:
        Pipe = context.Pipe

        def Process(self, *, target, args):
            assert target is provenance._runtime_child
            return context.Process(target=_controlled_strict_probe, args=args)

    def reject_parent_device_read(*args, **kwargs):
        pytest.fail("strict runtime inspection interrogated CUDA in its parent")

    checked = []
    providers = {"libcublas.so.13": {"/approved-fixture/libcublas.so.13": "fixture"}}
    monkeypatch.setattr(
        provenance.multiprocessing, "get_context", lambda _: ControlledContext()
    )
    monkeypatch.setattr(
        provenance,
        "_runtime_controls",
        lambda *_: {"backend": "cuda", "probe_control": True},
    )
    monkeypatch.setattr(numerics, "cuda_libraries", lambda: providers)
    monkeypatch.setattr(numerics, "loaded_cuda_libraries", checked.append)
    monkeypatch.setattr(torch.cuda, "device_count", reject_parent_device_read)
    monkeypatch.setattr(torch.cuda, "get_device_properties", reject_parent_device_read)

    def numerical_controls(kind):
        numerics.verify_owner(kind)
        return {"policy": "strict-v1", "effective": True}

    def admit_cuda_without_hardware():
        monkeypatch.setattr(
            numerics, "_cuda_admission", (os.getpid(), numerics._cuda_environment())
        )

    monkeypatch.setattr(numerics, "controls", numerical_controls)
    monkeypatch.setattr(numerics, "_admit_cuda", admit_cuda_without_hardware)
    initial = torch.cuda.is_initialized()
    with numerics.profile("cuda"):
        if index:
            with pytest.raises(provenance.OutputConflict, match="probe disagrees"):
                provenance.inspect_runtime("gpu", 1, [index], "strict-v1")
        else:
            facts, devices = provenance.inspect_runtime("gpu", 1, [index], "strict-v1")
            assert facts["selected"] == devices == [index]
            assert facts["probe_pid"] != os.getpid()
            assert facts["numerics"]["providers"] == {"libcublas.so.13": "fixture"}
    assert checked == [providers]
    assert torch.cuda.is_initialized() == initial
