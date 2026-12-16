"""Versioned per-input RNG ownership.

The capture/restore pattern and its round-trip regression originate in Ryan Ho's
PR #57. Unlike first-batch replay, these scopes are explicit and legacy is a no-op.
Keep Torch imports inside execution paths: the engine imports the native CLI.
"""

from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import random

POLICY = "record-v1"
BATCH_KEY = "_boltz_seed_policy"
AUDIT_KEY = "_boltz_record_execution"


def domain_seed(seed: int, domain: str) -> int:
    """SHA256 first eight little-endian bytes of version, domain and decimal seed."""
    payload = f"boltz/{POLICY}\0{domain}\0{seed}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


EMBEDDING_SEED = domain_seed(0, "preparation") % (2**31)


def configuration(seed: int, model_threads: int, phase: str = "structure") -> dict:
    """Build the primitive, spawn-safe configuration shared by loader and model."""
    result = {
        "version": POLICY,
        "seed": seed,
        "model_threads": model_threads,
        "phase": phase,
    }
    validate(result)
    return result


def validate(config: dict) -> None:
    if config.get("version") != POLICY:
        raise ValueError("Unsupported prediction seed policy")
    seed = config.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("record-v1 requires an explicit seed in 0..4294967295")
    if type(config.get("model_threads")) is not int or config["model_threads"] < 1:
        raise ValueError("record-v1 requires a positive model thread count")
    if config.get("phase") not in {"structure", "affinity"}:
        raise ValueError("Unsupported prediction phase")


def policy_digest(config: dict) -> str:
    validate(config)
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def capture_rng_state(device=None) -> dict:
    """Capture host RNGs and only the explicitly owned accelerator generator."""
    import numpy as np
    import torch

    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if device is not None:
        device = torch.device(device)
        kind = device.type
        if kind not in {"cpu", "cuda", "mps", "xpu"}:
            raise ValueError(f"record-v1 does not support RNG state for {kind}")
        if kind != "cpu":
            backend = getattr(torch, kind)
            index = (
                device.index
                if device.index is not None
                else (0 if kind == "mps" else backend.current_device())
            )
            value = (
                backend.get_rng_state()
                if kind == "mps"
                else backend.get_rng_state(index)
            )
            state["device"] = (kind, index, value)
    return state


def restore_rng_state(state: dict) -> None:
    """Restore states captured by :func:`capture_rng_state`."""
    import numpy as np
    import torch

    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "device" in state:
        kind, index, value = state["device"]
        backend = getattr(torch, kind)
        if kind == "mps":
            backend.set_rng_state(value)
        else:
            backend.set_rng_state(value, index)


@contextmanager
def rng_scope(config: dict, *, features: bool = False, device=None):
    """Own a record's random streams and CPU threads, including on exceptions."""
    import numpy as np
    import torch

    validate(config)
    state = capture_rng_state(device)
    threads = torch.get_num_threads()
    desired = 1 if features else config["model_threads"]
    seed = domain_seed(
        config["seed"], config["phase"] + ("-features" if features else "-model")
    )
    error = None
    try:
        if threads != desired:
            torch.set_num_threads(desired)
        random.seed(seed)
        np.random.seed(seed % 2**32)
        # torch.manual_seed also mutates other accelerator namespaces.
        torch.random.default_generator.manual_seed(seed)
        if "device" in state:
            kind, index, _ = state["device"]
            backend = getattr(torch, kind)
            if kind == "mps":
                backend.manual_seed(seed)
            else:
                with backend.device(index):
                    backend.manual_seed(seed)
        yield
    except BaseException as exc:
        error = exc
        raise
    finally:
        restoration_error = None
        try:
            restore_rng_state(state)
        except Exception as exc:
            restoration_error = exc
        try:
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)
        except Exception as exc:
            restoration_error = restoration_error or exc
        if restoration_error is not None:
            if error is None:
                raise restoration_error
            error.add_note(f"RNG/thread restoration also failed: {restoration_error}")


def record_features(function):
    """Wrap the real dataset path; no config means exactly the legacy path."""

    @wraps(function)
    def wrapped(self, *args, **kwargs):
        config = self.record_seed
        if config is None:
            return function(self, *args, **kwargs)
        with rng_scope(config, features=True):
            result = function(self, *args, **kwargs)
        result[BATCH_KEY] = policy_digest(config)
        return result

    return wrapped


def record_prediction(function):
    """Scope the full real predict_step, including direct calls outside Trainer."""

    @wraps(function)
    def wrapped(self, batch, *args, **kwargs):
        settings = self.predict_args or {}
        config = settings.get("record_seed")
        strict = settings.get("numerical_policy") == "strict-v1"
        if strict:
            from boltz.prediction.numerics import (
                checked_cuda_library_mappings,
                controls,
                finite_result,
            )

            import torch

            kind = self.device.type
            before_numerics = controls(kind)
            expected = getattr(self, "_strict_numerics", None)
            if expected is None or config is None:
                raise RuntimeError(
                    "strict-v1 requires an attested native CLI model and record-v1"
                )
            expected_controls = {k: v for k, v in expected.items() if k != "providers"}
            if before_numerics != expected_controls:
                raise RuntimeError(
                    "strict-v1 numerical controls differ before prediction"
                )
            precision = self._strict_precision
            mixed = precision == "bf16-mixed"
            if torch.is_autocast_enabled(kind) != mixed or (
                mixed and torch.get_autocast_dtype(kind) != torch.bfloat16
            ):
                raise RuntimeError(
                    "strict-v1 model autocast differs from the validated precision"
                )
        if config is None:
            if BATCH_KEY in batch:
                raise ValueError(
                    "record-v1 loader requires a matching model seed policy"
                )
            return function(self, batch, *args, **kwargs)
        validate(config)
        if len(batch["record"]) != 1:
            raise ValueError("record-v1 requires batch_size=1")
        if batch.get(BATCH_KEY) != [policy_digest(config)]:
            raise ValueError("record-v1 model and loader seed policies do not match")
        with rng_scope(config, device=self.device):
            from boltz.prediction.provenance import kernel_state

            before = kernel_state() if self.device.type == "cuda" else {}
            if strict and kind == "cuda":
                checked_cuda_library_mappings(expected["providers"])
            model_error = None
            try:
                result = function(self, batch, *args, **kwargs)
            except BaseException as exc:
                model_error = exc
                raise
            finally:
                if strict and kind == "cuda":
                    try:
                        loaded = checked_cuda_library_mappings(expected["providers"])
                    except Exception as exc:
                        if model_error is None:
                            raise
                        model_error.add_note(
                            f"CUDA provider verification also failed: {exc}"
                        )
            after = kernel_state() if self.device.type == "cuda" else {}
        result[AUDIT_KEY] = {"kernel_before": before, "kernel_after": after}
        if strict:
            after_numerics = controls(kind)
            if after_numerics != before_numerics or before != after:
                raise RuntimeError("strict-v1 numerical path changed during prediction")
            if not result["exception"] and not finite_result(result, config["phase"]):
                result = {
                    "exception": True,
                    "strict_failure": "nonfinite scientific output",
                    AUDIT_KEY: result[AUDIT_KEY],
                }
            result[AUDIT_KEY].update(
                numerics_before=before_numerics,
                numerics_after=after_numerics,
                cuda_providers=loaded if kind == "cuda" else {},
                precision=precision,
            )
        return result

    return wrapped
