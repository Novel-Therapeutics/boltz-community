"""Native record-v1 artifact validity and coordinator-only publication.

Receipts describe scientific content, not dispatch ownership. Incomplete requests
may be explicitly rerun. Every child writes to a private stage; only the CLI's
lock-holding coordinator calls ``publish``. No process identity is a cache key.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import importlib.metadata
import importlib.util
import json
import multiprocessing
import os
import re
from pathlib import Path
import shutil
import sys
import subprocess
import uuid

from boltz.prediction.seeding import EMBEDDING_SEED, POLICY
from boltz.upstream.output import OutputConflict, RECORD_MARKER

_TEMPLATE_ORDER = "ordered-candidates-v1"
STRICT_SCIENTIFIC_IDENTITY = "strict-runtime-v2"
_STRICT_EXECUTION_FIELDS = {
    "kernel_before",
    "kernel_after",
    "numerics_before",
    "numerics_after",
    "precision",
    "cuda_providers",
}

_CORE_SOFTWARE = (
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("rdkit", "rdkit"),
    ("numba", "numba"),
    ("llvmlite", "llvmlite"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("Bio", "biopython"),
    ("pytorch_lightning", "pytorch-lightning"),
    ("lightning_fabric", "lightning-fabric"),
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


@lru_cache(maxsize=None)
def _digest_unchanged(path, stat_identity):
    return digest(path)


def digest_once(path):
    stat = path.stat()
    return _digest_unchanged(
        path,
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
    )


def key(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def inventory(root: Path) -> dict:
    """Exact bytes for integrity, independent of file timestamps."""
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def sources() -> dict:
    """Hash actual installed predictor/preparation sources, not a Git label."""
    root = Path(__file__).resolve().parents[1]
    # Text renderers affect reporting, not model draws or raw structures.
    reporting = {"data/write/pdb.py", "data/write/mmcif.py"}
    return {
        p.relative_to(root).as_posix(): digest_once(p)
        for p in sorted(root.rglob("*.py"))
        if p.relative_to(root).as_posix() not in reporting
        and not p.relative_to(root).as_posix().startswith("_anthropic_engine/")
        and (
            not p.relative_to(root).as_posix().startswith("upstream/")
            or p.relative_to(root).as_posix() == "upstream/msa_features.py"
        )
    }


@lru_cache(maxsize=1)
def versions() -> dict:
    result = {"python": sys.version.split()[0]}
    for _, name in _CORE_SOFTWARE:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


@lru_cache(maxsize=None)
def _module_fingerprint(module_name, distribution):
    """Fingerprint importable code without executing optional GPU packages."""
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = None
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return {"version": version, "importable": False}
    roots = list(spec.submodule_search_locations or [])
    if not roots and spec.origin:
        roots = [spec.origin]
    files = {}
    for index, name in enumerate(roots):
        root = Path(name)
        paths = root.rglob("*") if root.is_dir() else [root]
        for path in sorted(paths):
            if path.is_file() and (
                path.suffix in {".py", ".so", ".pyd", ".dylib", ".dll", ".h", ".cuh"}
                or ".so." in path.name
            ):
                relative = (
                    path.relative_to(root).as_posix() if root.is_dir() else path.name
                )
                files[f"{index}/{relative}"] = digest_once(path)
        libraries = root.parent / (root.name + ".libs")
        if root.is_dir() and libraries.is_dir():
            for path in sorted(libraries.rglob("*")):
                if path.is_file():
                    files[f"{index}.libs/{path.relative_to(libraries).as_posix()}"] = (
                        digest_once(path)
                    )
    return {
        "version": version,
        "importable": True,
        "files": len(files),
        "sha256": key(files),
    }


def kernel_state():
    """Only inspect already-loaded native adapters; never import GPU providers."""
    names = (
        "boltz.model.layers.flashpairformer",
        "boltz.model.layers.triangular_mult",
        "boltz.model.layers.triangular_attention.primitives",
    )
    return {
        name: getattr(sys.modules.get(name), "_kernel_failure", {}).get("reason")
        is not None
        for name in names
    }


def host_controls():
    import torch

    return {
        "intraop_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        },
    }


@lru_cache(maxsize=1)
def runtime_libraries() -> dict:
    """Content identities for the actual numerical runtime, memoized per process."""
    import numpy._core._multiarray_umath as numpy_core
    from rdkit.Chem import rdchem
    import torch

    paths = {
        "numpy-core": Path(numpy_core.__file__),
        "rdkit-chem": Path(rdchem.__file__),
        "torch-extension": Path(torch._C.__file__),
    }
    for name in (
        "numpy.linalg._umath_linalg",
        "rdkit.Chem.rdDistGeom",
        "rdkit.Chem.rdForceFieldHelpers",
        "scipy.optimize._lsap",
    ):
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.origin:
            paths[name] = Path(spec.origin)
    for path in sorted((Path(torch.__file__).parent / "lib").iterdir()):
        if path.is_file() and path.suffix in {".so", ".dylib", ".dll"}:
            paths["torch-lib/" + path.name] = path
    return {name: digest_once(path) for name, path in paths.items()}


def _runtime_controls(kind, model_threads):
    """Host-known controls; these reads do not initialise an accelerator."""
    import torch

    if kind not in {"cpu", "cuda", "mps", "xpu"}:
        raise OutputConflict(
            "record-v1 requires an explicit cpu/gpu/mps/xpu accelerator"
        )
    result = {
        "versions": versions(),
        "backend": kind,
        "libraries": runtime_libraries(),
        "torch_build": torch.__config__.show(),
        "default_dtype": str(torch.get_default_dtype()),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "environment": {
            name: value
            for name, value in sorted(os.environ.items())
            if name.startswith("CUEQ_")
            or name
            in {
                "BOLTZ_DENOISER_CACHE",
                "CUBLAS_WORKSPACE_CONFIG",
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
            }
        },
    }
    # Host thread counts do not invalidate GPU numerics; CPU scopes use the
    # initiating count, rather than Lightning's rank-dependent divided count.
    if kind == "cpu":
        result["model_threads"] = model_threads
        result["interop_threads"] = torch.get_num_interop_threads()
        result["mkl_threads"] = os.environ.get("MKL_NUM_THREADS")
    if kind in {"cuda", "xpu"}:
        result["kernel_software"] = {
            name: _module_fingerprint(name, package)
            for name, package in (
                ("opt_core", "opt_core"),
                ("cuequivariance_torch", "cuequivariance-torch"),
                ("cuequivariance_ops_torch", "cuequivariance-ops-torch-cu13"),
                ("cuequivariance_ops", "cuequivariance-ops-cu13"),
                ("triton", "triton"),
                ("flash_attn", "flash-attn"),
            )
        }
    if kind == "cuda":
        from boltz.model.layers.flashpairformer import tier

        result.update(
            flashpairformer_tier=tier(),
            kernel_state=kernel_state(),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            reduced_precision={
                name: getattr(torch.backends.cuda.matmul, name)
                for name in (
                    "allow_fp16_reduced_precision_reduction",
                    "allow_bf16_reduced_precision_reduction",
                    "allow_fp16_accumulation",
                )
                if hasattr(torch.backends.cuda.matmul, name)
            },
        )
    return result


def runtime(
    backend: str, model_threads: int, indices=None, numerical_policy="native"
) -> dict:
    """Actual device facts plus effective numerical controls, without ordinals."""
    import torch

    kind = "cuda" if backend == "gpu" else backend
    result = _runtime_controls(kind, model_threads)
    if numerical_policy == "strict-v1":
        from boltz.prediction.numerics import (
            controls,
            cuda_library_seal,
            cuda_libraries,
            loaded_cuda_libraries,
        )

        result["numerics"] = controls(kind)
        if kind == "cuda":
            providers = cuda_libraries()
            loaded_cuda_libraries(providers)
            result["numerics"]["providers"] = cuda_library_seal(providers)
    if kind == "cpu":
        result["cpu"] = {
            "machine": __import__("platform").machine(),
            "capability": torch.backends.cpu.get_cpu_capability(),
        }
    elif kind in {"cuda", "xpu"}:
        module = getattr(torch, kind)
        count = module.device_count()
        selected = list(range(count)) if indices is None else indices
        devices = []
        for index in selected:
            prop = module.get_device_properties(index)
            devices.append(
                {
                    name: getattr(prop, name)
                    for name in (
                        "name",
                        "major",
                        "minor",
                        "total_memory",
                        "multi_processor_count",
                    )
                    if hasattr(prop, name)
                }
            )
        unique = {key(item): item for item in devices}
        if len(unique) != 1:
            raise OutputConflict(
                "record-v1 requires numerically homogeneous selected devices"
            )
        result["device"] = next(iter(unique.values()))
        if kind == "cuda":
            try:
                drivers = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=driver_version",
                        "--format=csv,noheader",
                    ],
                    text=True,
                    timeout=15,
                ).splitlines()
            except (OSError, subprocess.SubprocessError) as exc:
                raise OutputConflict(
                    "Cannot verify CUDA driver version for record-v1 reuse"
                ) from exc
            if not drivers or len(set(drivers)) != 1:
                raise OutputConflict("Cannot verify a homogeneous CUDA driver version")
            result.update(
                cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                driver=drivers[0],
            )
    else:
        import platform

        try:
            hardware = json.loads(
                subprocess.check_output(
                    ["system_profiler", "SPDisplaysDataType", "-json"],
                    text=True,
                    timeout=30,
                )
            )
            # Display names, serials and arrangements do not affect numerics.
            gpus = [
                {
                    name: value
                    for name, value in gpu.items()
                    if name
                    in {
                        "sppci_model",
                        "spdisplays_vendor",
                        "spdisplays_device-id",
                        "spdisplays_metal",
                        "spdisplays_cores",
                    }
                }
                for gpu in hardware["SPDisplaysDataType"]
            ]
        except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
            raise OutputConflict(
                "Cannot verify MPS device identity for record-v1 reuse"
            ) from exc
        result["device"] = {
            "machine": platform.machine(),
            "macos": platform.mac_ver()[0],
            "gpus": gpus,
        }
    return result


def _runtime_child(connection, backend, threads, devices, numerical_policy="native"):
    try:
        import torch

        # Match CLI controls in a clean process without poisoning a fork parent.
        torch.set_float32_matmul_precision("highest")
        if backend == "xpu":
            torch.use_deterministic_algorithms(True, warn_only=True)
        kind = "cuda" if backend == "gpu" else backend
        strict = numerical_policy == "strict-v1"
        scope = nullcontext()
        if strict:
            from boltz.prediction.numerics import profile

            scope = profile(kind)
        with scope:
            count = (
                getattr(torch, kind).device_count() if kind in {"cuda", "xpu"} else 1
            )
            indices = (
                devices
                if isinstance(devices, list)
                else list(range(count if devices == -1 else devices))
            )
            if kind in {"mps", "xpu"}:
                indices = indices[:1]
            facts = (
                runtime(backend, threads, indices, numerical_policy)
                if strict
                else runtime(backend, threads, indices)
            )
        connection.send({"runtime": facts, "count": count})
    except BaseException as error:
        connection.send({"error": f"{type(error).__name__}: {error}"})
    finally:
        connection.close()


def inspect_runtime(backend, threads, devices, numerical_policy="native"):
    if backend == "cpu":
        if numerical_policy == "strict-v1":
            return runtime(backend, threads, numerical_policy=numerical_policy), devices
        return runtime(backend, threads), devices
    controls = _runtime_controls("cuda" if backend == "gpu" else backend, threads)
    strict = numerical_policy == "strict-v1"
    if strict:
        from boltz.prediction.numerics import cuda_libraries, loaded_cuda_libraries

        providers = cuda_libraries()
        loaded_cuda_libraries(providers)
        expected_providers = {
            name: next(iter(files.values())) for name, files in providers.items()
        }
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    arguments = (sender, backend, threads, devices)
    if strict:
        arguments += (numerical_policy,)
    process = context.Process(target=_runtime_child, args=arguments)
    process.start()
    sender.close()
    try:
        if not receiver.poll(60):
            process.terminate()
            raise OutputConflict("Timed out verifying accelerator runtime")
        try:
            result = receiver.recv()
        except EOFError as error:
            raise OutputConflict(
                "Runtime probe exited without verified facts"
            ) from error
    finally:
        receiver.close()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
        if process.is_alive():
            raise OutputConflict("Runtime probe did not stop; no prediction dispatched")
    if "error" in result:
        raise OutputConflict(result["error"])
    # Device interrogation is isolated, but desired numerical controls belong
    # to this invocation, not to a fresh interpreter's defaults.
    if strict:
        from boltz.prediction.numerics import controls as numerical_controls

        observed = dict(result["runtime"]["numerics"])
        if (
            observed.pop("providers", None) != expected_providers
            or observed != numerical_controls("cuda")
            or any(
                result["runtime"].get(name) != value for name, value in controls.items()
            )
        ):
            raise OutputConflict(
                "strict-v1 runtime probe disagrees with invocation controls"
            )
    else:
        result["runtime"].update(controls)
    return result["runtime"], result["count"] if devices == -1 else devices


def _yaml_asset_path(parent: Path, value, field: str | None) -> Path | None:
    """Use the same input-relative paths for scientific identity and staging."""
    if not isinstance(value, str) or field not in {"msa", "cif", "pdb", "path"}:
        return None
    if field == "msa" and value in {"", "empty"}:
        return None
    return (parent / value).resolve()


def input_content(path: Path):
    """Typed input plus associated file bytes; filenames are only associations."""
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(path.read_text())

        def associated(value, field=None):
            if isinstance(value, dict):
                return {k: associated(v, k) for k, v in value.items()}
            if isinstance(value, list):
                return [associated(v, field) for v in value]
            asset = _yaml_asset_path(path.parent, value, field)
            if asset is not None:
                if asset.is_file():
                    return {"type": asset.suffix.lower(), "sha256": digest(asset)}
                raise OutputConflict(f"Input asset not found: {asset}")
            return value

        return {"format": "yaml", "content": associated(data)}
    from Bio import SeqIO

    records = []
    for record in SeqIO.parse(path, "fasta"):
        header = record.id.split("|")
        item = {
            "chain": header[0],
            "type": header[1].lower(),
            "sequence": str(record.seq),
        }
        if len(header) == 3 and header[2]:
            msa = header[2]
            item["msa"] = (
                msa
                if msa == "empty"
                else {"sha256": digest((path.parent / msa).resolve())}
            )
        records.append(item)
    return {"format": "fasta", "content": records}


def typed_artifact(path: Path):
    """Hash decoded array content and exact bytes for other prepared artifacts."""
    import numpy as np

    if path.suffix == ".npz":
        # Native constraint archives contain object fields from our own prepared assets.
        with np.load(path, allow_pickle=True) as arrays:
            result = {}
            for name in sorted(arrays.files):
                array = arrays[name]
                result[name] = {
                    "dtype": array.dtype.descr
                    if array.dtype.fields
                    else array.dtype.str,
                    "shape": list(array.shape),
                }
                if array.dtype.hasobject:
                    result[name]["content"] = array.tolist()
                else:
                    result[name]["sha256"] = hashlib.sha256(array.tobytes()).hexdigest()
            return result
    return digest(path)


def _prepared_artifact_key(relative: str, slot: str) -> str:
    """Read the slot-bearing component of a generated processed artifact path."""
    kind, _, path = relative.partition("/")
    outer, separator, nested = path.partition("/")
    suffix = {
        "structures": ".npz",
        "constraints": ".npz",
        "mols": ".pkl",
        "templates": "_T",
        "msa": "_M",
    }.get(kind)
    has_nested_key = kind in {"templates", "msa"}
    if (
        suffix is None
        or outer != slot + suffix
        or bool(separator) != has_nested_key
        or (has_nested_key and not nested)
    ):
        raise OutputConflict(f"{slot}: unexpected prepared artifact layout: {relative}")
    return f"{kind}/<slot>{suffix}{separator}{nested}"


def prepared_content(root: Path, record, artifacts):
    """Scientific content from THIS record's explicit preparation inventory."""
    data = asdict(record)
    slot = data.pop("id")
    msa_prefix = f"{slot}_M/"
    for chain in data["chains"]:
        msa = chain["msa_id"]
        if msa == -1:
            continue
        if (
            not isinstance(msa, str)
            or not msa.startswith(msa_prefix)
            or msa == msa_prefix
        ):
            raise OutputConflict(f"{slot}: unexpected prepared MSA identifier: {msa!r}")
        chain["msa_id"] = msa[len(slot) :]
    if data.get("affinity") is not None:
        data["affinity"].pop("output_id", None)
    for template in data.get("templates") or []:
        if template.get("threshold") == float("inf"):
            template["threshold"] = {"float": "+infinity"}
    metadata = {f"processed/records/{slot}.json", "processed/manifest.json"}
    files = {}
    for name in sorted(artifacts):
        if name.startswith("processed/") and name not in metadata:
            relative = _prepared_artifact_key(name.removeprefix("processed/"), slot)
            files[relative] = typed_artifact(root / name)
    return {"record": data, "artifacts": files}


def _preparation_view(path, stage, expected):
    """Unique private template basenames, using the existing native parser."""
    if path.suffix.lower() not in {".yaml", ".yml"}:
        return path, []
    import yaml

    schema = yaml.safe_load(path.read_text())
    if not schema.get("templates"):
        return path, []

    def absolute(value, field=None):
        if isinstance(value, dict):
            return {k: absolute(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [absolute(v, field) for v in value]
        asset = _yaml_asset_path(path.parent, value, field)
        return str(asset) if asset is not None else value

    schema = absolute(schema)
    directory = stage / "input-view"
    directory.mkdir()
    aliases = []
    for index, template in enumerate(schema["templates"]):
        kind = "cif" if "cif" in template else "pdb"
        source = Path(template[kind])
        suffix = "." + kind + (".gz" if source.suffix.lower() == ".gz" else "")
        alias = directory / (str(index) + suffix)
        shutil.copyfile(source, alias)
        if digest(alias) != expected["content"]["templates"][index][kind]["sha256"]:
            raise OutputConflict(
                "Template changed while constructing its preparation view"
            )
        template[kind] = str(alias)
        aliases.append(alias.stem)
    view = directory / path.name
    view.write_text(yaml.safe_dump(schema, sort_keys=False))
    return view, aliases


# _prepared_artifact_key reads the slot directories written by these normalizers.
def _normalise_template_names(root, record, aliases):
    """Keep each parsed template entry in a record-private artifact path."""
    mapping = {name: f"T/{index}" for index, name in enumerate(aliases)}
    moves = []
    for name, target in mapping.items():
        source = root / "processed/templates" / f"{record.id}_{name}.npz"
        temporary = source.with_name(uuid.uuid4().hex + ".tmp")
        source.rename(temporary)
        moves.append(
            (temporary, root / "processed/templates" / f"{record.id}_{target}.npz")
        )
    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
    if record.templates is not None:
        record = replace(
            record,
            templates=[replace(t, name=mapping[t.name]) for t in record.templates],
        )
    record.dump(root / "processed/records" / f"{record.id}.json")
    return record


def _normalise_msas(root, record):
    """Bind each chain to MSA arrays, independently of source filenames."""
    mapping, moves = {}, []
    for chain in record.chains:
        name = chain.msa_id
        if name == -1 or name in mapping:
            continue
        source = root / "processed/msa" / f"{name}.npz"
        identity = key(typed_artifact(source))
        target_name = f"{record.id}_M/{identity}"
        temporary = source.with_name(uuid.uuid4().hex + ".tmp")
        source.rename(temporary)
        moves.append(
            (temporary, root / "processed/msa" / f"{target_name}.npz", identity)
        )
        mapping[name] = target_name
    for source, target, identity in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if identity != key(typed_artifact(target)):
                raise OutputConflict("Conflicting prepared MSA content")
            source.unlink()
        else:
            source.rename(target)
    record = replace(
        record,
        chains=[
            replace(chain, msa_id=mapping.get(chain.msa_id, chain.msa_id))
            for chain in record.chains
        ],
    )
    record.dump(root / "processed/records" / f"{record.id}.json")
    return record


def _molecule_names(root, record, artifacts, mol_dir):
    import numpy as np
    import pickle
    from boltz.data import const

    names = set(const.canonical_tokens)
    for relative in artifacts:
        if relative.startswith(("processed/structures/", "processed/templates/")):
            with np.load(root / relative, allow_pickle=True) as arrays:
                names.update(str(name) for name in arrays["residues"]["name"])
    with (root / "processed/mols" / f"{record.id}.pkl").open("rb") as stream:
        extra = pickle.load(stream)  # noqa: S301 -- our own native preparation
    names.difference_update(set(extra) - set(const.canonical_tokens))
    return sorted(name for name in names if (mol_dir / f"{name}.pkl").is_file())


def _assets(kwargs, names):
    root = kwargs["mol_dir"].resolve()
    molecules = {}
    for name in names:
        path = root / f"{name}.pkl"
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise OutputConflict(
                f"Prepared molecule asset is missing or invalid: {name}"
            )
        molecules[name] = digest_once(path)
    return {
        "ccd": digest_once(kwargs["ccd_path"]) if not kwargs["boltz2"] else None,
        "molecules": molecules,
    }


def _base_request(request):
    return {k: v for k, v in request.items() if k != "assets"}


def output_slot(record, phase):
    """Affinity suffixes are unique only within their parent structure record."""
    if phase == "structure":
        return record.id
    from boltz.data.types import get_affinity_output_id

    return key([record.id, get_affinity_output_id(record)])


def _prepare_job(job):
    try:
        return _prepare_stage(job)
    except OutputConflict:
        raise
    except Exception as error:
        if not job[-1]["skip_bad_inputs"]:
            raise
        import click

        click.echo(f"Skipping {job[1].name}: {error}")
        return None


def _prepare_stage(job):
    process_inputs, path, stage, request, kwargs = job
    from boltz.data.types import Record

    if sources() != request["sources"]:
        raise OutputConflict(
            "Preparation worker source differs from its validated request"
        )
    if request["template_order"] != _TEMPLATE_ORDER:
        raise OutputConflict(
            "Preparation worker template order differs from its request"
        )
    view, aliases = _preparation_view(path, stage, request["input"])
    process_inputs(
        data=[view],
        out_dir=stage / "artifacts",
        embedding_seed=EMBEDDING_SEED,
        ordered_template_candidates=True,
        **kwargs,
    )
    record_path = stage / "artifacts" / "processed" / "records" / (path.stem + ".json")
    if not record_path.exists():
        return None
    if key(input_content(path)) != key(request["input"]):
        raise OutputConflict("Input or associated asset changed during preparation")
    record = _normalise_template_names(
        stage / "artifacts", Record.load(record_path), aliases
    )
    record = _normalise_msas(stage / "artifacts", record)
    (stage / "artifacts" / "processed" / "manifest.json").unlink()
    artifacts = inventory(stage / "artifacts")
    content = prepared_content(stage / "artifacts", record, artifacts)
    names = _molecule_names(stage / "artifacts", record, artifacts, kwargs["mol_dir"])
    request = {**request, "assets": _assets(kwargs, names)}
    ready(
        stage,
        request,
        audit={
            "slot": path.stem,
            "input_sha256": digest(path),
            "content": content,
            "molecule_names": names,
        },
        artifacts=artifacts,
    )
    return stage


def ready(
    stage: Path, request: dict, *, outcome="complete", audit=None, artifacts=None
):
    """Commit readiness only after the writer has closed the full artifact set."""
    value = {
        "version": POLICY,
        "request": request,
        "request_sha256": key(request),
        "outcome": outcome,
        "artifacts": inventory(stage / "artifacts") if artifacts is None else artifacts,
        "audit": audit or {},
    }
    if outcome == "complete" and not value["artifacts"]:
        raise OutputConflict("Cannot complete an empty artifact stage")
    value["scientific_sha256"] = _scientific_key(value)
    if "scientific_identity" in request:
        value["execution_proof_sha256"] = key(value["audit"].get("execution", {}))
    atomic_json(stage / "ready.json", value)
    return value


def _scientific_key(value):
    # Reporting, labels, host scheduling and timestamps are audit metadata.
    execution = value["audit"].get("execution", {})
    identity = {"request": value["request_sha256"], "execution": execution}
    request = value["request"]
    if "scientific_identity" in request:
        if request["scientific_identity"] != STRICT_SCIENTIFIC_IDENTITY:
            raise OutputConflict("Unknown scientific identity version")
        identity["scientific_identity"] = STRICT_SCIENTIFIC_IDENTITY
        # Keep integrity hashing defined for partial and failed execution proofs.
        # Successful execution is validated separately before publication/reuse.
        if isinstance(execution, dict):
            identity["execution"] = {
                name: proof
                for name, proof in execution.items()
                if name != "cuda_providers"
            }
    return key(identity)


def _verify_execution_integrity(value):
    if value.get("scientific_sha256") != _scientific_key(value):
        raise OutputConflict("Scientific execution receipt changed")
    if "scientific_identity" in value["request"] and value.get(
        "execution_proof_sha256"
    ) != key(value["audit"].get("execution", {})):
        raise OutputConflict("Full execution proof changed")


def strict_precision(value):
    """Match the existing native precision aliases to Lightning's runtime name."""
    return "32-true" if value == 32 else value


def _compatible_execution(value, request):
    runtime = request.get("runtime", {})
    actual = value["audit"].get("execution", {})
    marked = "scientific_identity" in request
    backend = runtime.get("backend")
    if marked and (
        backend not in {"cpu", "cuda"}
        or "numerics" not in runtime
        or not isinstance(actual, dict)
        or actual.keys() != _STRICT_EXECUTION_FIELDS
        or not isinstance(actual["cuda_providers"], dict)
    ):
        raise OutputConflict("Malformed strict-v1 execution proof")
    if "numerics" in runtime:
        expected_numerics = dict(runtime["numerics"])
        providers = expected_numerics.pop("providers", {})
        loaded = actual.get("cuda_providers", {})
        precision = strict_precision(request["settings"]["precision"])
        loaded_families = {name.rpartition(".so.")[0] for name in loaded}
        if (
            actual.get("precision") != precision
            or key(actual.get("numerics_before")) != key(expected_numerics)
            or key(actual.get("numerics_after")) != key(expected_numerics)
            or (
                (providers or (marked and backend == "cuda"))
                and not {"libcublas", "libcusolver"} <= loaded_families
            )
            or (marked and backend == "cpu" and loaded)
            or any(
                name not in providers
                or providers[name] != digest
                or (
                    marked
                    and (
                        not isinstance(digest, str)
                        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                    )
                )
                for name, digest in loaded.items()
            )
        ):
            raise OutputConflict(
                "strict-v1 execution proof differs from the validated numerical path"
            )
    expected = runtime.get("kernel_state")
    if marked and backend == "cpu":
        expected = {}
    if marked and not isinstance(expected, dict):
        raise OutputConflict("Missing strict-v1 kernel state in request")
    if expected is not None:
        if key(actual.get("kernel_before")) != key(expected) or key(
            actual.get("kernel_after")
        ) != key(expected):
            raise OutputConflict(
                "Native kernel fallback changed the verified numerical path; staged artifacts were retained. Use a stable kernel configuration in a fresh result directory."
            )


def verified(stage: Path):
    value = json.loads((stage / "ready.json").read_text())
    if (
        value["version"] != POLICY
        or key(value["request"]) != value["request_sha256"]
        or inventory(stage / "artifacts") != value["artifacts"]
    ):
        raise OutputConflict(f"Staged artifacts changed: {stage}")
    _verify_execution_integrity(value)
    return value


def publish(stage: Path, destination: Path, receipt: Path, request: dict):
    """Idempotent coordinator transition from immutable ready data to receipt."""
    value = verified(stage)
    if key(value["request"]) != key(request) or value["outcome"] != "complete":
        raise OutputConflict(f"Incompatible staged result: {stage}")
    _compatible_execution(value, request)
    for relative, wanted in value["artifacts"].items():
        source = stage / "artifacts" / relative
        target = destination / relative
        if not source.resolve().is_relative_to(
            (stage / "artifacts").resolve()
        ) or not target.resolve().is_relative_to(destination.resolve()):
            raise OutputConflict("Artifact escapes its stage")
        if target.exists():
            if digest(target) != wanted:
                raise OutputConflict(
                    f"Refusing to overwrite incompatible artifact: {target}"
                )
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    atomic_json(receipt, value)


class Session:
    """One lock-holding coordinator's view of per-slot artifact receipts."""

    def __init__(self, root: Path):
        # Digest reuse is invocation-local. No cached stat or package proof
        # silently carries over to a later CLI call in the same interpreter.
        _digest_unchanged.cache_clear()
        _module_fingerprint.cache_clear()
        runtime_libraries.cache_clear()
        versions.cache_clear()
        self.root = root
        self.meta = root / RECORD_MARKER
        self.stages = self.meta / "stages"
        self.stages.mkdir(exist_ok=True)
        self.source = sources()
        self.errors = []
        self.skipped_preparation = []
        self.prepared = {}
        self.eligible_structures = set()
        self.host_threads = None
        self.host_audit = host_controls()
        from boltz.upstream.contract import contract

        self.corrections = contract()["feature_corrections"]
        self._ready_by_request = None
        self._ready_by_slot = None

    def _index_ready(self):
        """Parse retained ready metadata once, never once per requested input."""
        if self._ready_by_request is not None:
            return
        self._ready_by_request, self._ready_by_slot = {}, {}
        for marker in sorted(self.stages.rglob("ready.json")):
            try:
                value = json.loads(marker.read_text())
                if (
                    value["version"] != POLICY
                    or key(value["request"]) != value["request_sha256"]
                ):
                    continue
                self._remember_ready(marker.parent, value)
            except (ValueError, KeyError, TypeError):
                # Unknown/private partial evidence is retained, never promoted.
                continue

    def _remember_ready(self, stage, value):
        phase, slot = value["request"]["phase"], value["audit"].get("slot")
        if slot is None:
            return
        self._ready_by_request.setdefault(
            (phase, slot, key(value["request"])), []
        ).append((stage, value))
        self._ready_by_slot.setdefault((phase, slot), []).append((stage, value))

    def _preparation_request(self, slot, base, kwargs):
        receipt = self.receipt("preparation", slot)
        if receipt.exists():
            value = json.loads(receipt.read_text())
            if key(_base_request(value["request"])) != key(base):
                raise OutputConflict(
                    f"{slot}: incompatible preparation identity; use a fresh result directory"
                )
            return {**base, "assets": _assets(kwargs, value["audit"]["molecule_names"])}
        self._index_ready()
        for _, value in self._ready_by_slot.get(("preparation", slot), []):
            if value["outcome"] == "complete" and key(
                _base_request(value["request"])
            ) == key(base):
                return {
                    **base,
                    "assets": _assets(kwargs, value["audit"]["molecule_names"]),
                }
        return base

    def stage(self, label):
        path = self.stages / (label + "-" + uuid.uuid4().hex)
        (path / "artifacts").mkdir(parents=True)
        return path

    def receipt(self, phase, slot):
        return self.meta / "receipts" / phase / (slot + ".json")

    def reuse(self, phase, slot, request):
        receipt = self.receipt(phase, slot)
        if receipt.exists():
            value = json.loads(receipt.read_text())
            if (
                value["version"] != POLICY
                or key(value["request"]) != key(request)
                or value["request_sha256"] != key(request)
                or value["outcome"] != "complete"
            ):
                raise OutputConflict(
                    f"{slot}: incompatible {phase} identity; use a fresh result directory"
                )
            for relative, wanted in value["artifacts"].items():
                path = self.root / relative
                if not path.is_file() or digest(path) != wanted:
                    raise OutputConflict(
                        f"{slot}: completed {phase} artifact changed: {path}"
                    )
            _verify_execution_integrity(value)
            _compatible_execution(value, request)
            return True
        self._index_ready()
        for stage, value in self._ready_by_request.get((phase, slot, key(request)), []):
            if value["outcome"] == "complete":
                publish(stage, self.root, receipt, request)
                return True
        return False

    def prepare(self, inputs, *, process_inputs, kwargs):
        """Workers receive a private result root, never a canonical destination."""
        from boltz.data.types import Manifest, Record

        seen = set()
        for path in inputs:
            if path.stem in seen:
                raise OutputConflict(f"Duplicate input stem: {path.stem}")
            seen.add(path.stem)
        # Test the actual volume's case behavior, rather than guessing from OS.
        probe = self.meta / ("case-probe-" + uuid.uuid4().hex)
        probe.touch()
        insensitive = probe.with_name(probe.name.upper()).exists()
        probe.unlink()
        if insensitive and len({p.stem.casefold() for p in inputs}) != len(inputs):
            raise OutputConflict("Input stems collide on this case-insensitive volume")
        settings = {
            name: kwargs[name]
            for name in (
                "boltz2",
                "max_msa_seqs",
                "msa_pairing_strategy",
                "use_msa_server",
            )
        }
        records, jobs, admitted = [], [], []
        for path in sorted(inputs):
            try:
                content = input_content(path)
            except Exception as error:
                if not kwargs["skip_bad_inputs"]:
                    raise
                import click

                click.echo(f"Skipping {path.name}: {error}")
                self.skipped_preparation.append(path.stem)
                continue
            request = {
                "phase": "preparation",
                "policy": POLICY,
                "embedding_seed": EMBEDDING_SEED,
                "template_order": _TEMPLATE_ORDER,
                "input": content,
                "settings": settings,
                "sources": self.source,
                "runtime": {
                    "versions": versions(),
                    "libraries": runtime_libraries(),
                },
                "input_corrections": self.corrections,
            }
            slot = path.stem
            try:
                request = self._preparation_request(slot, request, kwargs)
                if not self.reuse("preparation", slot, request):
                    if any(
                        (
                            self.root / "processed" / folder / f"{slot}{extension}"
                        ).exists()
                        for folder, extension in (
                            ("records", ".json"),
                            ("structures", ".npz"),
                            ("constraints", ".npz"),
                            ("mols", ".pkl"),
                        )
                    ):
                        raise OutputConflict(
                            f"{slot}: partial canonical preparation has no matching verified ready stage; use a fresh result directory"
                        )
                    stage = self.stage("preparation-" + slot)
                    jobs.append(
                        (process_inputs, path, stage, _base_request(request), kwargs)
                    )
                admitted.append(slot)
            except OutputConflict as error:
                self.errors.append(str(error))
        workers = min(kwargs["preprocessing_threads"], len(jobs))
        if workers > 1:
            with multiprocessing.Pool(workers) as pool:
                # Workers have no canonical paths or publishing authority.
                for stage in pool.imap(_prepare_job, jobs):
                    if stage is not None:
                        value = verified(stage)
                        self._remember_ready(stage, value)
                        publish(
                            stage,
                            self.root,
                            self.receipt("preparation", value["audit"]["slot"]),
                            value["request"],
                        )
        else:
            for job in jobs:
                stage = _prepare_job(job)
                if stage is not None:
                    value = verified(stage)
                    self._remember_ready(stage, value)
                    publish(
                        stage,
                        self.root,
                        self.receipt("preparation", value["audit"]["slot"]),
                        value["request"],
                    )
        for slot in admitted:
            receipt_path = self.receipt("preparation", slot)
            if not receipt_path.exists():
                if kwargs["skip_bad_inputs"]:
                    self.skipped_preparation.append(slot)
                else:
                    self.errors.append(f"{slot}: preparation failed")
                continue
            receipt = json.loads(receipt_path.read_text())
            record = Record.load(self.root / "processed" / "records" / (slot + ".json"))
            content = prepared_content(self.root, record, receipt["artifacts"])
            if content != receipt["audit"]["content"]:
                # JSON round-tripping represents dtype tuples as lists.
                if key(content) != key(receipt["audit"]["content"]):
                    raise OutputConflict(
                        f"{slot}: preparation content differs from its receipt"
                    )
            self.prepared[slot] = key(
                {
                    "content": content,
                    "assets": receipt["request"]["assets"],
                    "policy": POLICY,
                    "embedding_seed": EMBEDDING_SEED,
                    "template_order": receipt["request"]["template_order"],
                }
            )
            records.append(record)
        manifest = Manifest(records)
        (self.root / "processed").mkdir(exist_ok=True)
        manifest.dump(self.root / "processed" / "manifest.json")
        return manifest

    def phase(self, records, *, phase, checkpoint, settings, reporting, runtime_facts):
        """Partition compatible complete records and pending records per phase."""
        from boltz.data.types import Manifest

        pending, requests, labels = [], {}, {}
        checkpoint_hash = digest(checkpoint)
        for record in records:
            slot = output_slot(record, phase)
            labels[slot] = record.id
            request = {
                "phase": phase,
                "preparation": self.prepared[record.id],
                "policy": POLICY,
                "checkpoint": checkpoint_hash,
                "settings": settings,
                "sources": self.source,
                "runtime": runtime_facts,
                "input_corrections": self.corrections,
            }
            if "numerics" in runtime_facts:
                request["scientific_identity"] = STRICT_SCIENTIFIC_IDENTITY
            if runtime_facts["backend"] != "cpu":
                # Host core count is audited separately; feature threads are
                # fixed, and active accelerator numerics do not depend on it.
                request["settings"] = dict(settings)
                request["settings"]["record_seed"] = {
                    k: v
                    for k, v in settings["record_seed"].items()
                    if k != "model_threads"
                }
            if phase == "affinity":
                structure_receipt = self.receipt("structure", record.id)
                if (
                    record.id not in self.eligible_structures
                    or not structure_receipt.exists()
                ):
                    self.errors.append(
                        f"{record.id}: no verified structure for affinity"
                    )
                    continue
                request["structure"] = typed_artifact(
                    self.root
                    / "predictions"
                    / record.id
                    / f"pre_affinity_{record.id}.npz"
                )
                request["binder"] = asdict(record.affinity)
                request["binder"].pop("output_id", None)
            try:
                reused = self.reuse(phase, slot, request)
                if reused:
                    if phase == "structure":
                        self.eligible_structures.add(record.id)
                    receipt = json.loads(self.receipt(phase, slot).read_text())
                    if receipt["audit"].get("reporting") != reporting:
                        raise OutputConflict(
                            f"{slot}: reporting change cannot be materialized from retained outputs; use existing raw artifacts for downstream reporting"
                        )
                else:
                    prediction_dir = self.root / "predictions" / record.id
                    if phase == "structure":
                        partial = prediction_dir.exists() and any(
                            p.is_file() and not p.name.startswith("affinity_")
                            for p in prediction_dir.iterdir()
                        )
                    else:
                        from boltz.data.types import get_affinity_output_id

                        partial = (
                            prediction_dir
                            / f"affinity_{get_affinity_output_id(record)}.json"
                        ).exists()
                    if partial:
                        raise OutputConflict(
                            f"{record.id}: partial canonical {phase} output has no matching verified ready stage; refusing model dispatch"
                        )
                    pending.append(record)
                    requests[slot] = request
            except OutputConflict as error:
                self.errors.append(str(error))
        context = {
            "stage_root": str(self.stage(phase)) if pending else None,
            "requests": requests,
            "labels": labels,
            "phase": phase,
            "runtime": runtime_facts,
            "reporting": reporting,
            "host_threads": self.host_threads,
            "host_controls": self.host_audit,
        }
        return Manifest(pending), context

    def collect(self, context):
        """After normal rank joins, publish successes and defer known failures."""
        accounted = set()
        for marker in sorted(Path(context["stage_root"]).glob("*/ready.json")):
            value = verified(marker.parent)
            slot = value["audit"]["slot"]
            request = context["requests"].get(slot)
            if request is None or key(request) != key(value["request"]):
                raise OutputConflict("Writer staged an unexpected request")
            self._index_ready()
            self._remember_ready(marker.parent, value)
            accounted.add(slot)
            if value["outcome"] == "complete":
                try:
                    publish(
                        marker.parent,
                        self.root,
                        self.receipt(context["phase"], slot),
                        request,
                    )
                    if context["phase"] == "structure":
                        self.eligible_structures.add(slot)
                except OutputConflict as error:
                    self.errors.append(f"{context['labels'][slot]}: {error}")
            else:
                self.errors.append(
                    f"{context['labels'][slot]}: {context['phase']} prediction failed"
                )
        for slot in context["requests"].keys() - accounted:
            self.errors.append(
                f"{context['labels'][slot]}: no ready {context['phase']} result"
            )


def attest(context, trainer, module):
    """Every rank attests before the first model step; collective failure is safe."""
    import torch

    expected = context["runtime"]
    kind = module.device.type
    index = module.device.index or 0
    if "numerics" in expected:
        from boltz.prediction.numerics import check_model

        if module.predict_args.get("numerical_policy") != "strict-v1":
            raise OutputConflict(
                "strict-v1 writer requires the matching model numerical policy"
            )
        check_model(module)
        if {
            strict_precision(request["settings"]["precision"])
            for request in context["requests"].values()
        } != {trainer.precision}:
            raise OutputConflict(
                "strict-v1 Trainer precision differs from the validated request"
            )
        actual = runtime(kind, context["host_threads"], [index], "strict-v1")
    else:
        actual = runtime(kind, context["host_threads"], [index])
    expected_sources = {
        key(request["sources"]) for request in context["requests"].values()
    }
    actual = {"runtime": actual, "sources": key(sources())}
    facts = [None] * trainer.world_size
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_gather_object(facts, actual)
    else:
        facts = [actual]
    if len(expected_sources) != 1 or any(
        item["runtime"] != expected or item["sources"] not in expected_sources
        for item in facts
    ):
        raise OutputConflict(
            "Prediction rank runtime differs from the validated request; no prediction dispatched"
        )
    if "numerics" in expected:
        module._strict_numerics = expected["numerics"]
        module._strict_precision = trainer.precision


def staged_writer(function):
    """Keep real writer formats; redirect its entire batch to a private stage."""
    from functools import wraps

    @wraps(function)
    def wrapped(
        self,
        trainer,
        pl_module,
        prediction,
        batch_indices,
        batch,
        batch_idx,
        dataloader_idx,
    ):
        context = self.record_context
        if context is None:
            return function(
                self,
                trainer,
                pl_module,
                prediction,
                batch_indices,
                batch,
                batch_idx,
                dataloader_idx,
            )
        record = batch["record"][0]
        slot = output_slot(record, context["phase"])
        request = context["requests"][slot]
        from boltz.prediction.seeding import AUDIT_KEY

        execution = prediction.get(AUDIT_KEY, {})
        if (
            not prediction["exception"]
            and request.get("settings", {}).get("record_seed") is not None
            and not execution
        ):
            raise OutputConflict("record-v1 prediction is missing its execution proof")
        stage = Path(context["stage_root"]) / (slot + "-" + uuid.uuid4().hex)
        output = stage / "artifacts" / "predictions"
        output.mkdir(parents=True)
        previous = self.output_dir
        self.output_dir = output
        try:
            result = function(
                self,
                trainer,
                pl_module,
                prediction,
                batch_indices,
                batch,
                batch_idx,
                dataloader_idx,
            )
            ready(
                stage,
                context["requests"][slot],
                outcome="failed" if prediction["exception"] else "complete",
                audit={
                    "slot": slot,
                    "reporting": context["reporting"],
                    "host_threads": context["host_threads"],
                    "initiating_host_controls": context.get("host_controls"),
                    "rank_host_controls": host_controls(),
                    "execution": execution,
                    **(
                        {"failure_reason": prediction["strict_failure"]}
                        if "strict_failure" in prediction
                        else {}
                    ),
                },
            )
            return result
        finally:
            self.output_dir = previous

    return wrapped
