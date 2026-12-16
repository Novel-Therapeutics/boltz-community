"""Invocation-owned strict numerical controls for native prediction."""

import inspect
import os
import re
import sys
import threading
import warnings
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path

NATIVE = "native"
STRICT = "strict-v1"
_WORKSPACE = ":4096:8"
_GATE = threading.Lock()
_active = None
_cuda_admission = None
_CUDA_LIB = re.compile(
    r"^(lib(?:cublas(?:Lt)?|cusolver(?:Mg)?|cusparse(?:Lt)?|cudnn(?:_\w+)?|"
    r"cudart|nvJitLink|curand|cufft|nvrtc(?:-builtins)?|magma))\.so(?:\..*)?$"
)
_CUDA_ENV = (
    "CUBLAS_WORKSPACE_CONFIG",
    "CUBLASLT_WORKSPACE_SIZE",
    "CUDNN_CONV_WSCAP_DBG",
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "TORCH_CUBLASLT_UNIFIED_WORKSPACE",
    "TORCH_BLAS_PREFER_CUBLASLT",
    "TORCH_LINALG_PREFER_CUSOLVER",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
    "LD_PRELOAD",
    "LD_AUDIT",
    "LD_LIBRARY_PATH",
)
_CUDA_OVERRIDE = {
    "CUBLASLT_WORKSPACE_SIZE",
    "CUDNN_CONV_WSCAP_DBG",
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "TORCH_CUBLASLT_UNIFIED_WORKSPACE",
    "TORCH_BLAS_PREFER_CUBLASLT",
    "TORCH_LINALG_PREFER_CUSOLVER",
    "LD_PRELOAD",
    "LD_AUDIT",
}


def _cuda_environment():
    return {name: os.environ[name] for name in _CUDA_ENV if name in os.environ}


def _admit_cuda():
    import torch

    global _cuda_admission
    environment = _cuda_environment()
    if sys.platform != "linux" or torch.version.cuda is None:
        raise ValueError("strict-v1 CUDA requires a native Linux CUDA runtime")
    launch = Path("/proc/self/environ").read_bytes().split(b"\0")
    expected = f"CUBLAS_WORKSPACE_CONFIG={_WORKSPACE}".encode()
    if (
        environment.get("CUBLAS_WORKSPACE_CONFIG") != _WORKSPACE
        or expected not in launch
    ):
        raise ValueError(
            f"strict-v1 requires launch-time CUBLAS_WORKSPACE_CONFIG={_WORKSPACE}"
        )
    conflicting = sorted(_CUDA_OVERRIDE & environment.keys())
    if conflicting:
        raise ValueError("strict-v1 refuses CUDA overrides: " + ", ".join(conflicting))
    token = os.getpid(), environment
    if _cuda_admission is None:
        if torch.cuda.is_initialized() or torch.cuda._is_in_bad_fork():
            raise ValueError("strict-v1 must be admitted before CUDA is initialized")
        _cuda_admission = token
    elif _cuda_admission != token:
        raise ValueError("strict-v1 CUDA admission cannot be inherited or changed")


def _owned_controls():
    import torch

    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.utils.deterministic.fill_uninitialized_memory,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )


@contextmanager
def profile(kind):
    """Set reversible flags for one validated process and restore on exit."""
    import torch

    global _active
    owner = os.getpid(), threading.get_ident(), kind
    if _active == owner:
        verify_owner(kind)
        yield
        return
    if not _GATE.acquire(blocking=False):
        raise ValueError("strict-v1 refuses concurrent or inherited numerical scopes")
    previous = None
    original_error = None
    try:
        previous = _owned_controls()
        if kind == "cuda":
            _admit_cuda()
        _active = owner
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=r"(?i).*(?:does not have a deterministic implementation|"
                r"no deterministic implementation|nondeterministic.*deterministic algorithms).*",
            )
            torch.use_deterministic_algorithms(True, warn_only=False)
            torch.utils.deterministic.fill_uninitialized_memory = True
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            verify_owner(kind)
            yield
    except BaseException as error:
        original_error = error
        raise
    finally:
        try:
            if previous is not None and _owned_controls() != previous:
                deterministic, warn_only, fill, cudnn_deterministic, benchmark = (
                    previous
                )
                torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
                torch.utils.deterministic.fill_uninitialized_memory = fill
                torch.backends.cudnn.deterministic = cudnn_deterministic
                torch.backends.cudnn.benchmark = benchmark
        except Exception as restore_error:
            if original_error is None:
                raise
            original_error.add_note(
                f"Strict numerical control restoration also failed: {restore_error}"
            )
        finally:
            _active = None
            _GATE.release()


def verify_owner(kind):
    if _active != (os.getpid(), threading.get_ident(), kind):
        raise RuntimeError(
            "strict-v1 model execution requires the admitted native prediction scope"
        )
    from boltz.model.layers.denoiser_inference import cache_enabled

    if cache_enabled():
        raise RuntimeError("strict-v1 cannot use the optional denoiser cache")
    if _owned_controls() != (True, False, True, True, False):
        raise RuntimeError("strict-v1 deterministic controls changed during prediction")
    if kind == "cuda" and _cuda_admission != (os.getpid(), _cuda_environment()):
        raise RuntimeError(
            "strict-v1 CUDA launch environment changed during prediction"
        )


def prediction_invocation(function):
    """Keep the native callback intact and scope only the strict invocation."""
    signature = inspect.signature(function)

    @wraps(function)
    def invoke(*args, **kwargs):
        import click

        options = signature.bind(*args, **kwargs)
        options.apply_defaults()
        options = options.arguments
        if options["numerical_policy"] == NATIVE:
            if _active is not None:
                raise click.UsageError(
                    "Native prediction cannot enter an active strict-v1 scope"
                )
            return function(*args, **kwargs)
        if options["numerical_policy"] != STRICT:
            raise click.UsageError("Unsupported numerical policy")
        if (
            options["seed_policy"] != "record-v1"
            or not options["no_kernels"]
            or options["flash_attn"]
        ):
            raise click.UsageError(
                "strict-v1 requires --seed_policy record-v1, --no_kernels and flash attention off"
            )
        seed, devices, backend = (
            options["seed"],
            options["devices"],
            options["accelerator"],
        )
        if (
            type(seed) is not int
            or not 0 <= seed < 2**32
            or options["batch_size"] != 1
            or options["override"]
        ):
            raise click.UsageError(
                "strict-v1 requires an explicit uint32 seed, --batch_size 1 and no --override"
            )
        if backend not in {"cpu", "gpu"} or not (
            devices == 1
            or (backend == "gpu" and isinstance(devices, list) and len(devices) == 1)
        ):
            raise click.UsageError("strict-v1 requires CPU or one Linux CUDA device")
        from boltz.model.layers.denoiser_inference import cache_enabled

        try:
            if cache_enabled():
                raise ValueError(
                    "strict-v1 requires the optional denoiser cache to be off"
                )
            if (
                os.environ.get("BOLTZ2_OPT", "").strip().lower() not in {"", "off"}
                or {"boltz2_opt.stock_pred", "boltz2_opt.phase"} & sys.modules.keys()
            ):
                raise ValueError(
                    "strict-v1 requires the native CLI without the Boltz-2 engine"
                )
            kind = "cuda" if backend == "gpu" else backend
            stack = ExitStack()
            stack.enter_context(profile(kind))
        except (OSError, ValueError) as error:
            raise click.UsageError(str(error)) from error
        with stack:
            return function(*args, **kwargs)

    return invoke


def controls(kind):
    """Serializable effective non-provider controls for runtime and step proof."""
    import torch

    verify_owner(kind)
    deterministic, warn_only, fill, cudnn_deterministic, benchmark = _owned_controls()
    result = {
        "policy": STRICT,
        "deterministic": deterministic,
        "warn_only": warn_only,
        "fill_uninitialized_memory": fill,
        "cudnn_deterministic": cudnn_deterministic,
        "cudnn_benchmark": benchmark,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "fp32_precision": torch.backends.fp32_precision,
        "default_dtype": str(torch.get_default_dtype()),
    }
    if kind == "cuda":
        cuda, cudnn = torch.backends.cuda, torch.backends.cudnn
        result.update(
            environment={
                key: value
                for key, value in _cuda_environment().items()
                if key != "LD_LIBRARY_PATH"
            },
            cuda_matmul_fp32_precision=cuda.matmul.fp32_precision,
            cudnn_fp32_precision=cudnn.fp32_precision,
            cudnn_conv_fp32_precision=cudnn.conv.fp32_precision,
            cudnn_rnn_fp32_precision=cudnn.rnn.fp32_precision,
            matmul_tf32=cuda.matmul.allow_tf32,
            cudnn_tf32=cudnn.allow_tf32,
            blas=str(cuda.preferred_blas_library()),
            linalg=str(cuda.preferred_linalg_library()),
            reduced_precision={
                name: getattr(cuda.matmul, name)
                for name in (
                    "allow_fp16_reduced_precision_reduction",
                    "allow_bf16_reduced_precision_reduction",
                    "allow_fp16_accumulation",
                )
                if hasattr(cuda.matmul, name)
            },
            sdpa={
                name: getattr(cuda, f"{name}_sdp_enabled")()
                for name in ("flash", "mem_efficient", "math", "cudnn")
            },
        )
    return result


def check_model(module):
    """Verify effective eager model admission, including checkpoint options."""
    from torch._dynamo import OptimizedModule

    if any(
        getattr(module, name, False)
        for name in (
            "is_pairformer_compiled",
            "is_msa_compiled",
            "is_template_compiled",
        )
    ) or any(
        isinstance(child, OptimizedModule)
        or getattr(child, "_compiled_call_impl", None) is not None
        or getattr(child, "use_kernels", False)
        or getattr(child, "use_flash_attn", False)
        for child in module.modules()
    ):
        raise RuntimeError(
            "strict-v1 requires an eager model without optional kernels or flash attention"
        )


def _cuda_provider_identity(path):
    """Identify a provider by family and first version component of its real file."""
    match = _CUDA_LIB.fullmatch(path.name)
    abi = path.name.partition(".so.")[2].partition(".")[0]
    if match and re.fullmatch(r"[0-9]+", abi):
        family = match[1]
        return family, f"{family}.so.{abi}"
    raise RuntimeError(
        f"strict-v1 could not identify a versioned CUDA provider: {path}"
    )


def cuda_libraries():
    """Resolve numerical providers from known Torch, NVIDIA-wheel or Conda layouts."""
    import torch
    from boltz.prediction.provenance import digest_once

    torch_root = Path(torch.__file__).resolve().parent
    nvidia = torch_root.parent / "nvidia"
    roots = [torch_root / "lib", nvidia / "cu13" / "lib"]
    roots.extend(
        nvidia / name / "lib"
        for name in (
            "cublas",
            "cusolver",
            "cusparse",
            "cudnn",
            "cuda_runtime",
            "cuda_nvrtc",
            "nvjitlink",
            "curand",
            "cufft",
            "cusparselt",
        )
    )
    if (Path(sys.prefix) / "conda-meta").is_dir():
        roots.append(Path(sys.prefix) / "lib")
    paths = {}
    families = set()
    for root in roots:
        for path in root.glob("lib*.so*"):
            if _CUDA_LIB.fullmatch(path.name) and path.is_file():
                resolved = path.resolve(strict=True)
                family, name = _cuda_provider_identity(resolved)
                families.add(family)
                paths.setdefault(name, set()).add(resolved)
    required = {"libcublas", "libcublasLt", "libcusolver", "libcudnn", "libcudart"}
    if not required <= families or any(len(files) != 1 for files in paths.values()):
        raise RuntimeError(
            "strict-v1 could not resolve a unique supported CUDA numerical provider set"
        )
    return {
        name: {str(path): digest_once(path) for path in files}
        for name, files in sorted(paths.items())
    }


def cuda_library_seal(providers):
    """Project the discovered provider paths to the attested ABI content map."""
    return {name: next(iter(files.values())) for name, files in providers.items()}


def checked_cuda_library_mappings(expected):
    """Verify installed ABI content and the current mapped-provider snapshot."""
    providers = cuda_libraries()
    if cuda_library_seal(providers) != expected:
        raise RuntimeError("strict-v1 installed CUDA provider seal changed")
    return loaded_cuda_libraries(providers)


def _maps_identity(fields):
    return tuple(int(part, 16) for part in fields[3].split(":")), int(fields[4])


def _file_identity(info):
    return (os.major(info.st_dev), os.minor(info.st_dev)), info.st_ino


def _file_version(info):
    return _file_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _mapping_identity(path, expected):
    """Ask procfs for the identity of the approved path in the mapping view."""
    import ctypes
    import mmap

    # On layered filesystems stat can use a different device and inode namespace
    # from procfs. Map one private page without loading or executing any code.
    # This gives both files the same kernel mapping view without map_files access.
    if not expected[1]:
        return None
    try:
        with path.open("rb") as stream:
            if _file_version(os.fstat(stream.fileno())) != expected:
                return None
            with mmap.mmap(
                stream.fileno(),
                min(expected[1], mmap.PAGESIZE),
                access=mmap.ACCESS_COPY,
            ) as mapping:
                anchor = ctypes.c_char.from_buffer(mapping)
                try:
                    address = ctypes.addressof(anchor)
                finally:
                    del anchor
                for line in Path("/proc/self/maps").read_text().splitlines():
                    fields = line.split(maxsplit=5)
                    if len(fields) == 6 and int(fields[0].split("-")[0], 16) == address:
                        if fields[5].endswith(" (deleted)"):
                            return None
                        if _file_version(os.fstat(stream.fileno())) == expected:
                            return _maps_identity(fields)
                        return None
    except (OSError, ValueError):
        return None
    return None


def loaded_cuda_libraries(providers):
    """Bind mapped numerical libraries to approved files and their content."""
    from boltz.prediction.provenance import digest_once

    actual = {}
    verified = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or not parts[5].startswith("/"):
            continue
        path = Path(parts[5].removesuffix(" (deleted)"))
        if not _CUDA_LIB.fullmatch(path.name):
            continue
        if parts[5].endswith(" (deleted)"):
            raise RuntimeError(f"strict-v1 found an unverified CUDA provider: {path}")
        resolved = path.resolve()
        _, name = _cuda_provider_identity(resolved)
        known = providers.get(name, {})
        if str(resolved) not in known:
            raise RuntimeError(f"strict-v1 found an unverified CUDA provider: {path}")
        mapped = _maps_identity(parts)
        proof = resolved, mapped
        if proof in verified:
            continue
        before = _file_version(resolved.stat())
        if before[0] != mapped and _mapping_identity(resolved, before) != mapped:
            raise RuntimeError(
                f"strict-v1 CUDA provider changed since it was mapped or its identity cannot be verified: {path}"
            )
        digest = digest_once(resolved)
        if digest != known[str(resolved)] or _file_version(resolved.stat()) != before:
            raise RuntimeError(f"strict-v1 CUDA provider changed: {path}")
        if name in actual and actual[name] != digest:
            raise RuntimeError(
                f"strict-v1 found conflicting mapped CUDA provider digests for {name}"
            )
        actual[name] = digest
        verified.add(proof)
    return actual


def finite_result(prediction, phase):
    import torch

    coords = prediction["coords"][:, prediction["masks"][0].bool()]
    scores = (
        ("affinity_pred_value", "affinity_probability_binary")
        if phase == "affinity"
        else ("confidence_score",)
        if "confidence_score" in prediction
        else ()
    )
    return all(
        torch.isfinite(value).all().item()
        for value in (coords, *(prediction[name] for name in scores))
    )
