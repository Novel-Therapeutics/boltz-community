"""Strict native admission, restoration and provider-proof boundaries."""

import hashlib
import os
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from boltz.prediction import numerics


def test_profile_nesting_concurrency_warning_and_exception_restoration():
    original = numerics._owned_controls()
    initial_precision = torch.get_float32_matmul_precision()
    started = threading.Event()

    def competing_scope():
        started.set()
        with numerics.profile("cpu"):
            pytest.fail(
                "a concurrent strict profile acquired process-global Torch flags"
            )

    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        previous = tuple(warnings.filters)
        with pytest.raises(LookupError, match="caller failure"):
            with numerics.profile("cpu"):
                assert numerics._owned_controls() == (True, False, True, True, False)
                assert torch.get_float32_matmul_precision() == initial_precision
                with numerics.profile("cpu"):
                    assert torch.empty(1).isnan().all()
                with ThreadPoolExecutor(1) as executor:
                    contender = executor.submit(competing_scope)
                    assert started.wait(timeout=5)
                    with pytest.raises(ValueError, match="concurrent"):
                        contender.result(timeout=5)
                warnings.warn("unrelated diagnostic", RuntimeWarning)
                raise LookupError("caller failure")
        assert tuple(warnings.filters) == previous
        assert str(observed[-1].message) == "unrelated diagnostic"
    assert numerics._owned_controls() == original
    with pytest.raises(RuntimeError, match="requires the admitted"):
        numerics.controls("cpu")
    with numerics.profile("cpu"):
        assert numerics.controls("cpu")["policy"] == "strict-v1"


def test_cuda_admission_rejects_late_workspace_and_foreign_init(monkeypatch):
    monkeypatch.setattr(numerics.sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(numerics, "_cuda_admission", None)
    for name in numerics._CUDA_OVERRIDE:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    read = Path.read_bytes

    def read_environment(path):
        if str(path) == "/proc/self/environ":
            return launch
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", read_environment)
    launch = b""
    with pytest.raises(ValueError, match="launch-time"):
        numerics._admit_cuda()
    launch = b"CUBLAS_WORKSPACE_CONFIG=:4096:8\0"
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match="before CUDA is initialized"):
        numerics._admit_cuda()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    with monkeypatch.context() as env:
        env.setenv("LD_PRELOAD", "/conflicting-provider")
        with pytest.raises(ValueError, match="refuses CUDA overrides: LD_PRELOAD"):
            numerics._admit_cuda()
    with numerics.profile("cuda"):
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        numerics._admit_cuda()
        with monkeypatch.context() as env:
            env.setenv("LD_LIBRARY_PATH", "/changed-driver-search")
            with pytest.raises(RuntimeError, match="launch environment changed"):
                numerics.verify_owner("cuda")
            with pytest.raises(ValueError, match="cannot be inherited or changed"):
                numerics._admit_cuda()
        with monkeypatch.context() as inherited:
            pid = os.getpid()
            inherited.setattr(os, "getpid", lambda: pid + 1)
            with pytest.raises(ValueError, match="cannot be inherited or changed"):
                numerics._admit_cuda()


def test_cuda_control_getters_do_not_initialize_cuda(monkeypatch):
    def fake_admission():
        monkeypatch.setattr(
            numerics, "_cuda_admission", (os.getpid(), numerics._cuda_environment())
        )

    def forbidden_init():
        pytest.fail("CUDA control getters attempted lazy CUDA initialization")

    monkeypatch.setattr(numerics, "_admit_cuda", fake_admission)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden_init)
    initial = torch.cuda.is_initialized()
    with numerics.profile("cuda"):
        controls = numerics.controls("cuda")
        assert controls["policy"] == "strict-v1"
        assert controls["deterministic"] and not controls["warn_only"]
        assert controls["fill_uninitialized_memory"]
        assert controls["blas"] and controls["linalg"]
        assert set(controls["sdpa"]) == {"flash", "mem_efficient", "math", "cudnn"}
    assert torch.cuda.is_initialized() == initial


def test_mapped_cuda_provider_proof_binds_content_and_inode(tmp_path, monkeypatch):
    library = tmp_path / "libcublas.so.13"
    library.write_bytes(b"known provider fixture")
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    original = Path.read_text

    def map_line(path):
        info = path.stat()
        return f"00000000-00000000 r-xp 00000000 {os.major(info.st_dev):x}:{os.minor(info.st_dev):x} {info.st_ino} {path}\n"

    maps = map_line(library)

    def read(path, *args, **kwargs):
        return (
            maps if str(path) == "/proc/self/maps" else original(path, *args, **kwargs)
        )

    monkeypatch.setattr(Path, "read_text", read)
    expected = {"libcublas.so.13": {str(library.resolve()): digest}}
    assert numerics.loaded_cuda_libraries(expected) == {"libcublas.so.13": digest}
    replacement = tmp_path / "replacement"
    replacement.write_bytes(library.read_bytes())
    replacement.replace(library)
    with pytest.raises(RuntimeError, match="changed since it was mapped"):
        numerics.loaded_cuda_libraries(expected)
    maps = map_line(library)
    with pytest.raises(RuntimeError, match="unverified CUDA provider"):
        numerics.loaded_cuda_libraries({})


def test_profile_restores_warn_only_and_keeps_restoration_errors_local(
    monkeypatch,
):
    prior = numerics._owned_controls()
    setter = torch.use_deterministic_algorithms

    def fail_restore(enabled, *, warn_only=False):
        if warn_only:
            raise RuntimeError("injected restoration failure")
        setter(enabled, warn_only=warn_only)

    try:
        setter(True, warn_only=True)
        with numerics.profile("cpu"):
            assert numerics._owned_controls()[:2] == (True, False)
        assert numerics._owned_controls()[:2] == (True, True)

        monkeypatch.setattr(torch, "use_deterministic_algorithms", fail_restore)
        try:
            raise KeyError("unrelated caller error")
        except KeyError as outer:
            with pytest.raises(RuntimeError, match="injected restoration failure"):
                with numerics.profile("cpu"):
                    assert numerics._owned_controls()[:2] == (True, False)
            assert not getattr(outer, "__notes__", ())
        setter(True, warn_only=True)
        with pytest.raises(LookupError, match="model failed") as raised:
            with numerics.profile("cpu"):
                raise LookupError("model failed")
        assert "injected restoration failure" in raised.value.__notes__[0]
    finally:
        enabled, warn_only, fill, deterministic, benchmark = prior
        setter(enabled, warn_only=warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = benchmark


def test_direct_strict_model_requires_active_cli_and_attestation():
    from boltz.prediction.seeding import configuration
    from .test_record_integration import small_model

    model = small_model(True, configuration(1, 1))
    model.predict_args["numerical_policy"] = "strict-v1"
    with pytest.raises(
        RuntimeError, match="requires the admitted native prediction scope"
    ):
        model.predict_step({}, 0)
    with (
        numerics.profile("cpu"),
        pytest.raises(RuntimeError, match="requires an attested native CLI model"),
    ):
        model.predict_step({}, 0)


def test_strict_rejects_compilation_and_optional_kernel_paths():
    model = torch.nn.Sequential(torch.nn.Linear(1, 1))
    numerics.check_model(model)
    for target, flag in (
        (model[0], "use_kernels"),
        (model[0], "use_flash_attn"),
        (model, "is_pairformer_compiled"),
    ):
        setattr(target, flag, True)
        with pytest.raises(RuntimeError, match="requires an eager model"):
            numerics.check_model(model)
        setattr(target, flag, False)
    eager = model[0]
    model[0] = torch.compile(eager, backend="eager")
    with pytest.raises(RuntimeError, match="requires an eager model"):
        numerics.check_model(model)
    model[0] = eager
    numerics.check_model(model)
    eager.compile(backend="eager")
    with pytest.raises(RuntimeError, match="requires an eager model"):
        numerics.check_model(model)


def test_strict_attest_refuses_model_policy_and_trainer_precision():
    from types import SimpleNamespace

    from boltz.prediction.provenance import OutputConflict, attest

    context = {
        "runtime": {"numerics": {}},
        "requests": {"case": {"settings": {"precision": 32}}},
        "host_threads": 1,
    }
    module = torch.nn.Linear(1, 1)
    module.device = torch.device("cpu")
    module.predict_args = {}
    trainer = SimpleNamespace(precision="bf16-mixed")
    with pytest.raises(
        OutputConflict, match="requires the matching model numerical policy"
    ):
        attest(context, trainer, module)
    module.predict_args["numerical_policy"] = "strict-v1"
    with pytest.raises(OutputConflict, match="Trainer precision differs"):
        attest(context, trainer, module)


def test_strict_receipt_rejects_incompatible_execution_proofs():
    from boltz.prediction.provenance import (
        STRICT_SCIENTIFIC_IDENTITY,
        OutputConflict,
        _compatible_execution,
    )

    controls = {"policy": "strict-v1", "deterministic": True}
    providers = {"libcublas.so.13": "1" * 64, "libcusolver.so.12": "2" * 64}
    request = {
        "scientific_identity": STRICT_SCIENTIFIC_IDENTITY,
        "runtime": {"backend": "cpu", "numerics": controls},
        "settings": {"precision": 32},
    }
    proof = {
        "precision": "32-true",
        "numerics_before": controls,
        "numerics_after": controls,
        "cuda_providers": {},
        "kernel_before": {},
        "kernel_after": {},
    }

    def check(execution):
        _compatible_execution({"audit": {"execution": execution}}, request)

    check(proof)
    for incomplete in (
        [],
        {name: value for name, value in proof.items() if name != "cuda_providers"},
    ):
        with pytest.raises(OutputConflict, match="Malformed strict-v1 execution proof"):
            check(incomplete)
    for field in ("kernel_before", "kernel_after"):
        with pytest.raises(OutputConflict, match="Native kernel fallback changed"):
            check({**proof, field: {"kernels": True}})
    request["runtime"]["backend"] = "mps"
    with pytest.raises(OutputConflict, match="Malformed strict-v1 execution proof"):
        check(proof)
    request["runtime"]["backend"] = "cpu"
    with pytest.raises(OutputConflict, match="execution proof differs"):
        check({**proof, "cuda_providers": providers})
    request["runtime"] = {
        "backend": "cuda",
        "kernel_state": {},
        "numerics": {**controls, "providers": providers},
    }
    cuda_proof = {**proof, "cuda_providers": providers}
    check(cuda_proof)
    for bad in (
        {"numerics_before": {**controls, "warn_only": True}},
        {"numerics_after": {**controls, "deterministic": False}},
        {"precision": "bf16-mixed"},
        {"cuda_providers": {"libcublas.so.13": providers["libcublas.so.13"]}},
        {"cuda_providers": {**providers, "libcusolver.so.12": "wrong"}},
        {"cuda_providers": {**providers, "libcublas.so.12": "unknown"}},
    ):
        with pytest.raises(OutputConflict, match="execution proof differs"):
            check({**cuda_proof, **bad})

    # Matching a malformed digest in the declared seal cannot validate it.
    nonhex_seal = {**providers, "libcusolver.so.12": "g" * 64}
    request["runtime"]["numerics"]["providers"] = nonhex_seal
    with pytest.raises(OutputConflict, match="execution proof differs"):
        check({**cuda_proof, "cuda_providers": nonhex_seal})


def test_strict_finiteness_checks_valid_atoms_and_headline_scores():
    result = {
        "coords": torch.tensor([[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]]]),
        "masks": torch.tensor([[True, False]]),
        "confidence_score": torch.ones(1),
        "affinity_pred_value": torch.ones(1),
        "affinity_probability_binary": torch.ones(1),
    }
    for phase in ("structure", "affinity"):
        assert numerics.finite_result(result, phase)
    for field, phase in (
        ("confidence_score", "structure"),
        ("affinity_pred_value", "affinity"),
        ("affinity_probability_binary", "affinity"),
    ):
        assert not numerics.finite_result(
            {**result, field: torch.tensor([float("inf")])}, phase
        )


@pytest.mark.parametrize("layout", ["per-package-wheel", "cu13", "conda"])
def test_cuda_provider_roots_and_alias_deduplication(tmp_path, monkeypatch, layout):
    torch_home = tmp_path / "site-packages" / "torch"
    torch_home.mkdir(parents=True)
    monkeypatch.setattr(torch, "__file__", str(torch_home / "__init__.py"))
    monkeypatch.setattr(numerics.sys, "prefix", str(tmp_path))
    nvidia = torch_home.parent / "nvidia"
    path_by_name = {}
    for name, package in (
        ("libcublas", "cublas"),
        ("libcublasLt", "cublas"),
        ("libcusolver", "cusolver"),
        ("libcudnn", "cudnn"),
        ("libcudart", "cuda_runtime"),
    ):
        if layout == "conda":
            (tmp_path / "conda-meta").mkdir(exist_ok=True)
            root = tmp_path / "lib"
        else:
            root = (
                nvidia / (package if layout == "per-package-wheel" else "cu13") / "lib"
            )
        root.mkdir(parents=True, exist_ok=True)
        file = root / f"{name}.so.13.1"
        file.write_bytes(name.encode())
        file.with_name(f"{name}.so.13").symlink_to(file.name)
        path_by_name[name] = file
    assert numerics.cuda_libraries() == {
        f"{name}.so.13": {
            str(path.resolve()): hashlib.sha256(name.encode()).hexdigest()
        }
        for name, path in path_by_name.items()
    }
    duplicate = torch_home / "lib" / "libcublas.so.13.2"
    duplicate.parent.mkdir()
    duplicate.write_bytes(b"another version")
    with pytest.raises(
        RuntimeError, match="unique supported CUDA numerical provider set"
    ):
        numerics.cuda_libraries()
    duplicate.unlink()
    path_by_name["libcublas"].unlink()
    with pytest.raises(
        RuntimeError, match="unique supported CUDA numerical provider set"
    ):
        numerics.cuda_libraries()


@pytest.fixture
def mixed_cuda_providers(tmp_path, monkeypatch):
    torch_home = tmp_path / "site-packages" / "torch"
    torch_home.mkdir(parents=True)
    monkeypatch.setattr(torch, "__file__", str(torch_home / "__init__.py"))
    monkeypatch.setattr(numerics.sys, "prefix", str(tmp_path))
    (tmp_path / "conda-meta").mkdir()
    nvidia = torch_home.parent / "nvidia"
    files = {}
    for root, filename, name in (
        (nvidia / "cu13/lib", "libcublas.so.13.1", "libcublas.so.13"),
        (nvidia / "cu13/lib", "libcublasLt.so.13", "libcublasLt.so.13"),
        (nvidia / "cu13/lib", "libcusolver.so.12", "libcusolver.so.12"),
        (nvidia / "cublas/lib", "libcublas.so.12.9", "libcublas.so.12"),
        (nvidia / "cublas/lib", "libcublasLt.so.12", "libcublasLt.so.12"),
        (
            nvidia / "cuda_nvrtc/lib",
            "libnvrtc-builtins.so.13.0",
            "libnvrtc-builtins.so.13",
        ),
        (tmp_path / "lib", "libcudnn.so.9", "libcudnn.so.9"),
        (tmp_path / "lib", "libcudnn_ops.so.9", "libcudnn_ops.so.9"),
        (torch_home / "lib", "libcudart.so.13", "libcudart.so.13"),
    ):
        root.mkdir(parents=True, exist_ok=True)
        path = root.resolve() / filename
        path.write_bytes(filename.encode())
        files[name] = path
    blas = files["libcublas.so.13"]
    blas.with_name("libcublas.so").symlink_to(blas.name)
    blas.with_name("libcublas.so.13").symlink_to(blas.name)
    blas.with_name("libcublas.so.99").symlink_to(blas.name)
    return files


def _procfs_line(path):
    info = path.stat()
    return f"00000000-00000000 r-xp 00000000 {os.major(info.st_dev):x}:{os.minor(info.st_dev):x} {info.st_ino} {path}"


def test_mixed_cuda_providers_through_collection_and_reuse(
    tmp_path, monkeypatch, mixed_cuda_providers
):
    from boltz.prediction.provenance import (
        STRICT_SCIENTIFIC_IDENTITY,
        OutputConflict,
        Session,
        atomic_json,
        key,
        publish,
        ready,
        verified,
    )
    from boltz.upstream.output import record_output

    files = mixed_cuda_providers
    providers = numerics.cuda_libraries()
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in files.items()
    }
    assert providers == {
        name: {str(path): hashes[name]} for name, path in files.items()
    }
    # Use a versioned alias even for one maps entry to check keying after resolution.
    mapped = [
        path.with_name("libcublas.so.99") if name == "libcublas.so.13" else path
        for name, path in files.items()
        if name != "libnvrtc-builtins.so.13"
    ]
    original = Path.read_text
    maps = "\n".join(_procfs_line(path) for path in mapped)
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            maps if str(path) == "/proc/self/maps" else original(path, *args, **kwargs)
        ),
    )
    actual = numerics.loaded_cuda_libraries(providers)
    assert actual == {
        name: digest
        for name, digest in hashes.items()
        if name != "libnvrtc-builtins.so.13"
    }
    maps += "\n" + _procfs_line(files["libnvrtc-builtins.so.13"])
    all_loaded = numerics.loaded_cuda_libraries(providers)
    assert all_loaded == hashes
    controls = {"policy": "strict-v1", "deterministic": True}
    request = {
        "phase": "structure",
        "scientific_identity": STRICT_SCIENTIFIC_IDENTITY,
        "runtime": {
            "backend": "cuda",
            "kernel_state": {},
            "numerics": {**controls, "providers": hashes},
        },
        "settings": {"precision": 32},
    }
    execution = {
        "precision": "32-true",
        "numerics_before": controls,
        "numerics_after": controls,
        "cuda_providers": actual,
        "kernel_before": {},
        "kernel_after": {},
    }
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        stage_root = session.stage("structure")
        proofs = {
            "a_failed": ["partial failure proof"],
            "b_malformed": {**execution, "unknown": "field"},
            "mismatch": {
                **execution,
                "cuda_providers": {
                    **actual,
                    "libcublas.so.12": actual["libcublas.so.13"],
                },
            },
            "valid": execution,
            "valid_full": {**execution, "cuda_providers": all_loaded},
        }
        stages = {}
        for slot, proof in proofs.items():
            stage = stage_root / slot
            raw = stage / f"artifacts/predictions/{slot}/raw.npz"
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"controlled output")
            stages[slot] = ready(
                stage,
                request,
                outcome="failed" if slot == "a_failed" else "complete",
                audit={"slot": slot, "reporting": {}, "execution": proof},
            )
        context = {
            "stage_root": str(stage_root),
            "phase": "structure",
            "requests": dict.fromkeys(proofs, request),
            "labels": {slot: slot for slot in proofs},
        }
        session.collect(context)
        assert session.errors == [
            "a_failed: structure prediction failed",
            "b_malformed: Malformed strict-v1 execution proof",
            "mismatch: strict-v1 execution proof differs from the validated numerical path",
        ]
        assert verified(stage_root / "a_failed") == stages["a_failed"]
        assert not session.receipt("structure", "a_failed").exists()
        assert not session.receipt("structure", "b_malformed").exists()

        partial = stages["valid"]
        full = stages["valid_full"]
        assert partial["scientific_sha256"] == full["scientific_sha256"]
        assert partial["execution_proof_sha256"] != full["execution_proof_sha256"]
        assert partial["execution_proof_sha256"] == key(execution)
        assert full["execution_proof_sha256"] == key(proofs["valid_full"])
        assert (root / "predictions/valid/raw.npz").read_bytes() == b"controlled output"
        assert not (root / "predictions/mismatch").exists()
        assert not session.receipt("structure", "mismatch").exists()
        assert (
            stage_root / "mismatch/artifacts/predictions/mismatch/raw.npz"
        ).is_file()
        reopened = Session(root)
        assert reopened.reuse("structure", "valid", request)
        assert reopened.reuse("structure", "valid_full", request)
        with pytest.raises(OutputConflict, match="execution proof differs"):
            reopened.reuse("structure", "mismatch", request)

        stage = stage_root / "valid"
        receipt = session.receipt("structure", "valid")
        alternate = {
            **partial,
            "audit": {**partial["audit"], "execution": full["audit"]["execution"]},
        }
        atomic_json(receipt, alternate)
        with pytest.raises(OutputConflict, match="Full execution proof changed"):
            reopened.reuse("structure", "valid", request)
        atomic_json(stage / "ready.json", alternate)
        recovery_receipt = tmp_path / "recovered.json"
        with pytest.raises(OutputConflict, match="Full execution proof changed"):
            verified(stage)
        with pytest.raises(OutputConflict, match="Full execution proof changed"):
            publish(stage, root, recovery_receipt, request)
        assert not recovery_receipt.exists()
        with pytest.raises(OutputConflict, match="Full execution proof changed"):
            Session(root).collect(context)
        receipt.unlink()  # Simulate interrupted publication with canonical artifacts.
        with pytest.raises(OutputConflict, match="Full execution proof changed"):
            Session(root).reuse("structure", "valid", request)
        atomic_json(stage / "ready.json", partial)
        assert Session(root).reuse("structure", "valid", request)
        assert receipt.read_bytes() == (stage / "ready.json").read_bytes()

        files["libcublas.so.12"].write_bytes(b"updated CUDA 12 provider")
        changed_hashes = {
            name: next(iter(entry.values()))
            for name, entry in numerics.cuda_libraries().items()
        }
        assert changed_hashes != hashes
        assert {name for name in hashes if changed_hashes[name] != hashes[name]} == {
            "libcublas.so.12"
        }
        new_request = {
            **request,
            "runtime": {
                **request["runtime"],
                "numerics": {**controls, "providers": changed_hashes},
            },
        }
        assert key(request) != key(new_request)
        with pytest.raises(OutputConflict, match="incompatible structure identity"):
            reopened.reuse("structure", "valid", new_request)


def test_cuda_provider_refuses_unversioned_real_file(monkeypatch, mixed_cuda_providers):
    providers = numerics.cuda_libraries()
    # A versioned entry pointing at a real unversioned file cannot supply an ABI.
    path = mixed_cuda_providers["libcudnn.so.9"]
    target = path.with_name("libcudnn.so")
    path.rename(target)
    path.symlink_to(target.name)
    with pytest.raises(
        RuntimeError, match="could not identify a versioned CUDA provider"
    ):
        numerics.cuda_libraries()

    original = Path.read_text
    maps = _procfs_line(target)
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            maps if str(path) == "/proc/self/maps" else original(path, *args, **kwargs)
        ),
    )
    with pytest.raises(
        RuntimeError, match="could not identify a versioned CUDA provider"
    ):
        numerics.loaded_cuda_libraries(providers)


def test_mapped_cuda_provider_refuses_conflicting_digests(tmp_path, monkeypatch):
    files = [tmp_path / f"libcublas.so.13.{minor}" for minor in (1, 2)]
    for path in files:
        path.write_bytes(path.name.encode())
    original = Path.read_text
    maps = "\n".join(_procfs_line(path) for path in files)
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            maps if str(path) == "/proc/self/maps" else original(path, *args, **kwargs)
        ),
    )
    providers = {
        "libcublas.so.13": {
            str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        }
    }
    with pytest.raises(RuntimeError, match="conflicting mapped CUDA provider digests"):
        numerics.loaded_cuda_libraries(providers)


def _fixture_maps(contents, *paths):
    """Keep the kernel's address and identity fields for this test's file."""
    wanted = {str(path) for path in paths}
    return "\n".join(
        line
        for line in contents.splitlines()
        if len(fields := line.split(maxsplit=5)) == 6 and fields[5] in wanted
    )


def test_linux_mapping_fixture_filters_unrelated_providers_by_exact_path(tmp_path):
    library = tmp_path / "provider fixtures" / "libcublas.so.13"
    owned = f"1000-2000 r-xp 00000000 fe:af 888 {library}"
    unrelated = f"3000-4000 r-xp 00000000 fe:af 999 {tmp_path}/libcublas.so.13"
    prefix_match = f"5000-6000 r-xp 00000000 fe:af 444 {library}.1"
    assert _fixture_maps("\n".join((unrelated, owned, prefix_match)), library) == owned


@pytest.mark.skipif(sys.platform != "linux", reason="requires real Linux procfs")
def test_real_linux_mapped_provider_view(monkeypatch, mixed_cuda_providers):
    import mmap
    from contextlib import ExitStack

    providers = numerics.cuda_libraries()
    files = mixed_cuda_providers
    library = files["libcublas.so.13"]
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        contents = original_read(path, *args, **kwargs)
        return (
            _fixture_maps(contents, *files.values())
            if str(path) == "/proc/self/maps"
            else contents
        )

    monkeypatch.setattr(Path, "read_text", read)
    version = numerics._file_version(library.stat())
    assert numerics._mapping_identity(library, version) is not None
    with ExitStack() as stack:
        for path in files.values():
            stream = stack.enter_context(path.open("rb"))
            stack.enter_context(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))
        file_identity = numerics._file_identity
        # Force the layered-filesystem branch, but both mappings and procfs
        # identities are real, and the path/fd stat views still agree.
        monkeypatch.setattr(
            numerics,
            "_file_identity",
            lambda value: ((999, 0), file_identity(value)[1] + 1),
        )
        assert numerics.loaded_cuda_libraries(providers) == {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in files.items()
        }


def test_provider_mapping_namespace_comparison_retains_digest_and_deleted_checks(
    tmp_path,
    monkeypatch,
):
    library = tmp_path / "libcublas.so.13"
    library.write_bytes(b"approved library fixture")
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    original = Path.read_text
    fixture_map = f"00-ff r-xp 00000000 fe:af 888 {library}\n"
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            fixture_map
            if str(path) == "/proc/self/maps"
            else original(path, *args, **kwargs)
        ),
    )
    result = ((0xFE, 0xAF), 888)
    visited = []

    def mapped_view(path, version):
        assert path == library.resolve()
        assert version == numerics._file_version(library.stat())
        visited.append(path)
        return result

    monkeypatch.setattr(numerics, "_mapping_identity", mapped_view)
    accepted = {"libcublas.so.13": {str(library.resolve()): digest}}
    assert numerics.loaded_cuda_libraries(accepted) == {"libcublas.so.13": digest}
    assert visited == [library.resolve()]
    result = ((0xFE, 0xAF), 889)
    with pytest.raises(RuntimeError, match="changed since it was mapped"):
        numerics.loaded_cuda_libraries(accepted)
    result = ((0xFE, 0xAF), 888)
    with pytest.raises(RuntimeError, match="CUDA provider changed:"):
        numerics.loaded_cuda_libraries(
            {"libcublas.so.13": {str(library.resolve()): "wrong"}}
        )
    fixture_map = fixture_map.rstrip() + " (deleted)\n"
    with pytest.raises(RuntimeError, match="unverified CUDA provider"):
        numerics.loaded_cuda_libraries(accepted)


@pytest.mark.parametrize(
    "boundary", ["before", "after", "on_error", "unknown_mapping", "lazy_load"]
)
def test_strict_model_checks_installed_and_mapped_cuda_providers(
    tmp_path, monkeypatch, mixed_cuda_providers, boundary
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from boltz.prediction import provenance, seeding

    files = mixed_cuda_providers
    installed = numerics.cuda_libraries()
    seal = numerics.cuda_library_seal(installed)
    names = ("libcublas.so.13", "libcusolver.so.12")
    maps = "\n".join(_procfs_line(files[name]) for name in names)
    read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            maps if str(path) == "/proc/self/maps" else read_text(path, *args, **kwargs)
        ),
    )
    initially_mapped = {name: seal[name] for name in names}
    assert numerics.loaded_cuda_libraries(installed) == initially_mapped
    if boundary == "unknown_mapping":
        unknown = files["libcublas.so.13"].parent.parent / "libnvrtc.so.13"
        unknown.write_bytes(b"unsealed")
        maps += "\n" + _procfs_line(unknown)
    controls = {"policy": "strict-v1", "deterministic": True}
    monkeypatch.setattr(numerics, "controls", lambda kind: controls)
    monkeypatch.setattr(provenance, "kernel_state", dict)
    generator = torch.Generator()
    monkeypatch.setattr(
        torch.cuda, "get_rng_state", lambda index: generator.get_state()
    )
    monkeypatch.setattr(
        torch.cuda, "set_rng_state", lambda state, index: generator.set_state(state)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    monkeypatch.setattr(torch.cuda, "manual_seed", generator.manual_seed)
    config = seeding.configuration(1, torch.get_num_threads())
    model = SimpleNamespace(
        device=torch.device("cuda:0"),
        predict_args={"numerical_policy": "strict-v1", "record_seed": config},
        _strict_numerics={**controls, "providers": seal},
        _strict_precision="32-true",
    )
    changed = files["libnvrtc-builtins.so.13"]

    launched = []

    @seeding.record_prediction
    def step(module, batch):
        nonlocal maps
        launched.append(True)
        torch.rand(1, generator=generator)
        if boundary == "lazy_load":
            maps += "\n" + _procfs_line(changed)
            return {
                "exception": False,
                "coords": torch.ones(1, 1, 3),
                "masks": torch.ones(1, 1, dtype=torch.bool),
                "confidence_score": torch.ones(1),
            }
        if boundary != "before":
            changed.write_bytes(b"replacement")
        if boundary == "on_error":
            raise ValueError("model failed")
        return {"exception": True}

    batch = {"record": [object()], seeding.BATCH_KEY: [seeding.policy_digest(config)]}
    original_rng = generator.get_state()
    if boundary == "before":
        changed.write_bytes(b"replacement")
    expected_message = (
        "unverified CUDA provider"
        if boundary == "unknown_mapping"
        else "installed CUDA provider seal changed"
    )
    if boundary == "lazy_load":
        result = step(model, batch)
        assert result["exception"] is False
        proof = result[seeding.AUDIT_KEY]
        assert proof == {
            "kernel_before": {},
            "kernel_after": {},
            "numerics_before": controls,
            "numerics_after": controls,
            "precision": "32-true",
            "cuda_providers": {
                **initially_mapped,
                "libnvrtc-builtins.so.13": seal["libnvrtc-builtins.so.13"],
            },
        }
        request = {
            "phase": "structure",
            "scientific_identity": provenance.STRICT_SCIENTIFIC_IDENTITY,
            "runtime": {
                "backend": "cuda",
                "kernel_state": {},
                "numerics": {**controls, "providers": seal},
            },
            "settings": {"precision": 32},
        }
        receipts = []
        for name, execution in (
            ("before", {**proof, "cuda_providers": initially_mapped}),
            ("after", proof),
        ):
            stage = tmp_path / name
            (stage / "artifacts").mkdir(parents=True)
            (stage / "artifacts" / "raw").write_bytes(b"fixture")
            receipt = provenance.ready(stage, request, audit={"execution": execution})
            provenance._compatible_execution(receipt, request)
            receipts.append(receipt)
        before, after = receipts
        assert before["scientific_sha256"] == after["scientific_sha256"]
        assert before["execution_proof_sha256"] != after["execution_proof_sha256"]
    elif boundary == "on_error":
        with pytest.raises(ValueError, match="model failed") as error:
            step(model, batch)
        assert any(expected_message in note for note in error.value.__notes__)
    else:
        with pytest.raises(RuntimeError, match=expected_message):
            step(model, batch)
    assert torch.equal(generator.get_state(), original_rng)
    assert launched == (
        [True] if boundary in {"after", "on_error", "lazy_load"} else []
    )
    if boundary in {"before", "after", "on_error"}:
        assert changed.read_bytes() == b"replacement"


def test_strict_cpu_model_step_does_not_access_cuda(monkeypatch):
    from types import SimpleNamespace

    from boltz.prediction import seeding

    def unexpected(*args, **kwargs):
        pytest.fail("strict CPU step accessed CUDA")

    monkeypatch.setattr(numerics, "cuda_libraries", unexpected)
    monkeypatch.setattr(torch.cuda, "_lazy_init", unexpected)
    config = seeding.configuration(1, torch.get_num_threads())
    batch = {"record": [object()], seeding.BATCH_KEY: [seeding.policy_digest(config)]}

    @seeding.record_prediction
    def step(module, batch):
        torch.rand(1)
        return {"exception": True}

    with numerics.profile("cpu"):
        model = SimpleNamespace(
            device=torch.device("cpu"),
            predict_args={"numerical_policy": "strict-v1", "record_seed": config},
            _strict_numerics=numerics.controls("cpu"),
            _strict_precision="32-true",
        )
        rng = torch.get_rng_state()
        for _ in range(2):
            proof = step(model, batch)[seeding.AUDIT_KEY]
            assert proof["cuda_providers"] == {}
            assert torch.equal(torch.get_rng_state(), rng)


def test_historical_strict_receipts_keep_original_integrity_and_version(tmp_path):
    from types import SimpleNamespace

    from boltz.prediction.provenance import (
        STRICT_SCIENTIFIC_IDENTITY,
        OutputConflict,
        Session,
        atomic_json,
        key,
        publish,
        ready,
        verified,
    )
    from boltz.upstream.output import record_output

    controls = {"policy": "strict-v1", "deterministic": True}
    runtime = {"backend": "cpu", "numerics": controls}
    execution = {
        "kernel_before": {},
        "kernel_after": {},
        "numerics_before": controls,
        "numerics_after": controls,
        "cuda_providers": {},
        "precision": "32-true",
    }
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        checkpoint = tmp_path / "model.ckpt"
        checkpoint.write_bytes(b"checkpoint identity fixture")
        record = SimpleNamespace(id="sample")
        session.prepared[record.id] = "prepared"
        settings = {"precision": 32}
        phase = dict(
            phase="structure",
            checkpoint=checkpoint,
            settings=settings,
            reporting={},
            runtime_facts=runtime,
        )
        pending, context = session.phase([record], **phase)
        assert pending.records == [record]
        current = context["requests"][record.id]
        assert current["scientific_identity"] == STRICT_SCIENTIFIC_IDENTITY
        historical = {
            name: value
            for name, value in current.items()
            if name != "scientific_identity"
        }
        stage = session.stage("historical")
        (stage / "artifacts/raw").write_bytes(b"raw")
        old = ready(
            stage, historical, audit={"slot": record.id, "execution": execution}
        )
        assert old["scientific_sha256"] == key(
            {"request": key(historical), "execution": execution}
        )
        assert "execution_proof_sha256" not in old
        assert verified(stage) == old
        assert not Session(root).reuse("structure", record.id, current)

        receipt = session.receipt("structure", record.id)
        publish(stage, root, receipt, historical)
        original = receipt.read_bytes()
        session = Session(root)
        session.prepared[record.id] = "prepared"
        pending, _ = session.phase([record], **phase)
        assert pending.records == []
        assert "incompatible structure identity" in session.errors[0]
        assert receipt.read_bytes() == original

        unknown = {**historical, "scientific_identity": "unknown"}
        atomic_json(
            stage / "ready.json",
            {**old, "request": unknown, "request_sha256": key(unknown)},
        )
        with pytest.raises(OutputConflict, match="Unknown scientific identity version"):
            verified(stage)
