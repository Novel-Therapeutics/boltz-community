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
    expected = {"libcublas": {str(library.resolve()): digest}}
    assert numerics.loaded_cuda_libraries(expected) == {"libcublas": digest}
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
        OutputConflict,
        _compatible_execution,
        _scientific_key,
    )

    controls = {"policy": "strict-v1", "deterministic": True}
    providers = {"libcublas": "blas", "libcusolver": "solver"}
    request = {"runtime": {"numerics": controls}, "settings": {"precision": 32}}
    proof = {
        "precision": "32-true",
        "numerics_before": controls,
        "numerics_after": controls,
        "cuda_providers": {},
    }

    def check(execution):
        ready = {"request_sha256": "request", "audit": {"execution": execution}}
        ready["scientific_sha256"] = _scientific_key(ready)
        _compatible_execution(ready, request)

    check(proof)
    with pytest.raises(OutputConflict, match="execution proof differs"):
        check({**proof, "cuda_providers": providers})
    request["runtime"]["numerics"] = {**controls, "providers": providers}
    cuda_proof = {**proof, "cuda_providers": providers}
    check(cuda_proof)
    for bad in (
        {"numerics_before": {**controls, "warn_only": True}},
        {"numerics_after": {**controls, "deterministic": False}},
        {"precision": "bf16-mixed"},
        {"cuda_providers": {"libcublas": "blas"}},
        {"cuda_providers": {**providers, "libcusolver": "wrong"}},
    ):
        with pytest.raises(OutputConflict, match="execution proof differs"):
            check({**cuda_proof, **bad})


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
        name: {str(path.resolve()): hashlib.sha256(name.encode()).hexdigest()}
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


def _fixture_maps(contents, path):
    """Keep the kernel's address and identity fields for this test's file."""
    return "\n".join(
        line
        for line in contents.splitlines()
        if len(fields := line.split(maxsplit=5)) == 6 and fields[5] == str(path)
    )


def test_linux_mapping_fixture_filters_unrelated_providers_by_exact_path(tmp_path):
    library = tmp_path / "provider fixtures" / "libcublas.so.13"
    owned = f"1000-2000 r-xp 00000000 fe:af 888 {library}"
    unrelated = f"3000-4000 r-xp 00000000 fe:af 999 {tmp_path}/libcublas.so.13"
    prefix_match = f"5000-6000 r-xp 00000000 fe:af 444 {library}.1"
    assert _fixture_maps("\n".join((unrelated, owned, prefix_match)), library) == owned


@pytest.mark.skipif(sys.platform != "linux", reason="requires real Linux procfs")
def test_real_linux_mapped_provider_view(tmp_path, monkeypatch):
    import mmap

    library = tmp_path.resolve() / "libcublas.so.13"
    library.write_bytes(b"synthetic bytes, never loaded or executed")
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        contents = original_read(path, *args, **kwargs)
        return (
            _fixture_maps(contents, library)
            if str(path) == "/proc/self/maps"
            else contents
        )

    monkeypatch.setattr(Path, "read_text", read)
    version = numerics._file_version(library.stat())
    assert numerics._mapping_identity(library, version) is not None
    with (
        library.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ),
    ):
        file_identity = numerics._file_identity
        # Force the layered-filesystem branch, but both mappings and procfs
        # identities are real, and the path/fd stat views still agree.
        monkeypatch.setattr(
            numerics,
            "_file_identity",
            lambda value: ((999, 0), file_identity(value)[1] + 1),
        )
        assert numerics.loaded_cuda_libraries(
            {"libcublas": {str(library.resolve()): digest}}
        ) == {"libcublas": digest}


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
    accepted = {"libcublas": {str(library.resolve()): digest}}
    assert numerics.loaded_cuda_libraries(accepted) == {"libcublas": digest}
    assert visited == [library.resolve()]
    result = ((0xFE, 0xAF), 889)
    with pytest.raises(RuntimeError, match="changed since it was mapped"):
        numerics.loaded_cuda_libraries(accepted)
    result = ((0xFE, 0xAF), 888)
    with pytest.raises(RuntimeError, match="CUDA provider changed:"):
        numerics.loaded_cuda_libraries({"libcublas": {str(library.resolve()): "wrong"}})
    fixture_map = fixture_map.rstrip() + " (deleted)\n"
    with pytest.raises(RuntimeError, match="unverified CUDA provider"):
        numerics.loaded_cuda_libraries(accepted)
