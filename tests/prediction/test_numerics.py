"""Strict native admission, restoration and provider-proof boundaries."""

import hashlib
import os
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
    numerics._admit_cuda()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    numerics._admit_cuda()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/changed-driver-search")
    with pytest.raises(ValueError, match="cannot be inherited or changed"):
        numerics._admit_cuda()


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
