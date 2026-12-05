"""Native record-v1 artifact validity and coordinator-only publication.

Receipts describe scientific content, not dispatch ownership. Incomplete requests
may be explicitly rerun. Every child writes to a private stage; only the CLI's
lock-holding coordinator calls ``publish``. No process identity is a cache key.
"""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import subprocess
import uuid

from boltz.prediction.seeding import EMBEDDING_SEED, POLICY
from boltz.upstream.output import OutputConflict, RECORD_MARKER


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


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
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*.py"))
        if p.relative_to(root).as_posix() not in reporting
        and not p.relative_to(root)
        .as_posix()
        .startswith(("_anthropic_engine/", "upstream/"))
    }


def versions() -> dict:
    result = {"python": sys.version.split()[0]}
    for name in ("torch", "numpy", "pytorch-lightning", "rdkit", "numba"):
        result[name] = importlib.metadata.version(name)
    return result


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
    for path in sorted((Path(torch.__file__).parent / "lib").iterdir()):
        if path.is_file() and path.suffix in {".so", ".dylib", ".dll"}:
            paths["torch-lib/" + path.name] = path
    return {name: digest(path) for name, path in paths.items()}


def runtime(backend: str, model_threads: int, indices=None) -> dict:
    """Numerical controls; ordinals, UUIDs and identical-device counts are transport."""
    import torch

    kind = "cuda" if backend == "gpu" else backend
    if kind not in {"cpu", "cuda", "mps", "xpu"}:
        raise OutputConflict(
            "record-v1 requires an explicit cpu/gpu/mps/xpu accelerator"
        )
    result = {
        "versions": versions(),
        "backend": kind,
        "libraries": runtime_libraries(),
        "torch_build": torch.__config__.show(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "interop_threads": torch.get_num_interop_threads(),
        "environment": {
            name: value
            for name, value in sorted(os.environ.items())
            if name.startswith("CUEQ_")
            or name
            in {
                "BOLTZ_DENOISER_CACHE",
                "CUBLAS_WORKSPACE_CONFIG",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
            }
        },
    }
    # Host thread counts do not invalidate GPU numerics; CPU scopes use the
    # initiating count, rather than Lightning's rank-dependent divided count.
    if kind == "cpu":
        result["model_threads"] = model_threads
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
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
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


def _runtime_child(connection, backend, threads, devices):
    try:
        import torch

        # Match CLI controls in a clean process without poisoning a fork parent.
        torch.set_float32_matmul_precision("highest")
        if backend == "xpu":
            torch.use_deterministic_algorithms(True, warn_only=True)
        kind = "cuda" if backend == "gpu" else backend
        count = getattr(torch, kind).device_count() if kind in {"cuda", "xpu"} else 1
        indices = (
            devices
            if isinstance(devices, list)
            else list(range(count if devices == -1 else devices))
        )
        if kind in {"mps", "xpu"}:
            indices = indices[:1]
        connection.send({"runtime": runtime(backend, threads, indices), "count": count})
    except BaseException as error:
        connection.send({"error": f"{type(error).__name__}: {error}"})
    finally:
        connection.close()


def inspect_runtime(backend, threads, devices):
    if backend == "cpu":
        return runtime(backend, threads), devices
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_runtime_child, args=(sender, backend, threads, devices)
    )
    process.start()
    sender.close()
    try:
        if not receiver.poll(60):
            process.terminate()
            raise OutputConflict("Timed out verifying accelerator runtime")
        result = receiver.recv()
    finally:
        receiver.close()
        process.join()
    if "error" in result:
        raise OutputConflict(result["error"])
    return result["runtime"], result["count"] if devices == -1 else devices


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
            if (
                isinstance(value, str)
                and field in {"msa", "cif", "pdb", "path"}
                and value not in {"empty", "auto"}
            ):
                asset = (path.parent / value).resolve()
                # Match parse_boltz_schema's input-relative asset resolution.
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
    """Scientific arrays/chemistry without ZIP timestamps or outer slot IDs."""
    import numpy as np

    if path.suffix == ".npz":
        # Native constraint archives contain scalar None/object fields. These
        # are our own prepared assets, just like the molecule pickle above.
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
    if path.suffix == ".pkl":
        import pickle
        from rdkit import Chem

        with path.open("rb") as stream:
            molecules = pickle.load(stream)  # noqa: S301 -- native prepared assets
        return {
            name: {
                "molecule": Chem.MolToMolBlock(mol),
                "conformers": [
                    conf.GetPositions().tolist() for conf in mol.GetConformers()
                ],
                "properties": mol.GetPropsAsDict(includePrivate=True),
            }
            for name, mol in sorted(molecules.items())
        }
    return digest(path)


def prepared_content(root: Path, record):
    data = asdict(record)
    slot = data.pop("id")
    for chain in data["chains"]:
        msa = chain["msa_id"]
        if isinstance(msa, str) and msa.startswith(slot + "_"):
            chain["msa_id"] = msa[len(slot) :]
    if data.get("affinity") is not None:
        data["affinity"].pop("output_id", None)
    # Template's scientific name identifies its association; outer record IDs
    # are generated filename prefixes, not template identities.
    for template in data.get("templates") or []:
        if template["name"].startswith(slot + "_"):
            template["name"] = template["name"][len(slot) :]
        if template.get("threshold") == float("inf"):
            template["threshold"] = {"float": "+infinity"}
    files = {}
    for path in sorted((root / "processed").rglob("*")):
        if (
            path.is_file()
            and path.parent.name != "records"
            and (path.stem == slot or path.name.startswith(slot + "_"))
        ):
            relative = path.relative_to(root / "processed").as_posix()
            # Only an outer prefix is transport; preserve template/MSA association.
            relative = relative.replace("/" + slot + ".", "/<slot>.").replace(
                "/" + slot + "_", "/<slot>_"
            )
            files[relative] = typed_artifact(path)
    return {"record": data, "artifacts": files}


def output_slot(record, phase):
    """Affinity suffixes are unique only within their parent structure record."""
    if phase == "structure":
        return record.id
    from boltz.data.types import get_affinity_output_id

    return key([record.id, get_affinity_output_id(record)])


def _prepare_job(job):
    process_inputs, path, stage, request, kwargs = job
    from boltz.data.types import Record

    if sources() != request["sources"]:
        raise OutputConflict(
            "Preparation worker source differs from its validated request"
        )
    process_inputs(
        data=[path],
        out_dir=stage / "artifacts",
        embedding_seed=EMBEDDING_SEED,
        **kwargs,
    )
    record_path = stage / "artifacts" / "processed" / "records" / (path.stem + ".json")
    if not record_path.exists():
        return None
    record = Record.load(record_path)
    content = prepared_content(stage / "artifacts", record)
    (stage / "artifacts" / "processed" / "manifest.json").unlink()
    ready(
        stage,
        request,
        audit={"slot": path.stem, "input_sha256": digest(path), "content": content},
    )
    return stage


def ready(stage: Path, request: dict, *, outcome="complete", audit=None):
    """Commit readiness only after the writer has closed the full artifact set."""
    value = {
        "version": POLICY,
        "request": request,
        "request_sha256": key(request),
        "outcome": outcome,
        "artifacts": inventory(stage / "artifacts"),
        "audit": audit or {},
    }
    if outcome == "complete" and not value["artifacts"]:
        raise OutputConflict("Cannot complete an empty artifact stage")
    atomic_json(stage / "ready.json", value)
    return value


def verified(stage: Path):
    value = json.loads((stage / "ready.json").read_text())
    if (
        value["version"] != POLICY
        or key(value["request"]) != value["request_sha256"]
        or inventory(stage / "artifacts") != value["artifacts"]
    ):
        raise OutputConflict(f"Staged artifacts changed: {stage}")
    return value


def publish(stage: Path, destination: Path, receipt: Path, request: dict):
    """Idempotent coordinator transition from immutable ready data to receipt."""
    value = verified(stage)
    if key(value["request"]) != key(request) or value["outcome"] != "complete":
        raise OutputConflict(f"Incompatible staged result: {stage}")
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
        self.root = root
        self.meta = root / RECORD_MARKER
        self.stages = self.meta / "stages"
        self.stages.mkdir(exist_ok=True)
        self.source = sources()
        self.errors = []
        self.prepared = {}
        self.eligible_structures = set()
        self.host_threads = None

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
            return True
        for marker in sorted(self.stages.rglob("ready.json")):
            value = json.loads(marker.read_text())
            if (
                key(value["request"]) == key(request)
                and value["outcome"] == "complete"
                and value["audit"].get("slot") == slot
            ):
                publish(marker.parent, self.root, receipt, request)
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
        assets = {
            "ccd": digest(kwargs["ccd_path"]) if not kwargs["boltz2"] else None,
            "molecules": inventory(kwargs["mol_dir"]),
        }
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
            request = {
                "phase": "preparation",
                "policy": POLICY,
                "embedding_seed": EMBEDDING_SEED,
                "input": input_content(path),
                "assets": assets,
                "settings": settings,
                "sources": self.source,
                "runtime": {"versions": versions(), "libraries": runtime_libraries()},
            }
            slot = path.stem
            try:
                if not self.reuse("preparation", slot, request):
                    stage = self.stage("preparation-" + slot)
                    jobs.append((process_inputs, path, stage, request, kwargs))
                admitted.append((slot, request))
            except OutputConflict as error:
                self.errors.append(str(error))
        workers = min(kwargs["preprocessing_threads"], len(jobs))
        if workers > 1:
            with multiprocessing.Pool(workers) as pool:
                # Workers have no canonical paths or publishing authority.
                for stage in pool.imap(_prepare_job, jobs):
                    if stage is not None:
                        value = verified(stage)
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
                    publish(
                        stage,
                        self.root,
                        self.receipt("preparation", value["audit"]["slot"]),
                        value["request"],
                    )
        for slot, request in admitted:
            receipt_path = self.receipt("preparation", slot)
            if not receipt_path.exists():
                self.errors.append(f"{slot}: preparation failed")
                continue
            receipt = json.loads(receipt_path.read_text())
            record = Record.load(self.root / "processed" / "records" / (slot + ".json"))
            content = prepared_content(self.root, record)
            if content != receipt["audit"]["content"]:
                # JSON round-tripping represents dtype tuples as lists.
                if key(content) != key(receipt["audit"]["content"]):
                    raise OutputConflict(
                        f"{slot}: preparation content differs from its receipt"
                    )
            self.prepared[slot] = key(content)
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
            }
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
                    receipt = json.loads(self.receipt(phase, slot).read_text())
                    if receipt["audit"].get("reporting") != reporting:
                        raise OutputConflict(
                            f"{slot}: reporting change cannot be materialized from retained outputs; use existing raw artifacts for downstream reporting"
                        )
                    if phase == "structure":
                        self.eligible_structures.add(record.id)
                else:
                    pending.append(record)
                    requests[slot] = request
            except OutputConflict as error:
                self.errors.append(str(error))
        context = {
            "stage_root": str(self.stage(phase)),
            "requests": requests,
            "labels": labels,
            "phase": phase,
            "runtime": runtime_facts,
            "reporting": reporting,
            "host_threads": self.host_threads,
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
            accounted.add(slot)
            if value["outcome"] == "complete":
                publish(
                    marker.parent,
                    self.root,
                    self.receipt(context["phase"], slot),
                    request,
                )
                if context["phase"] == "structure":
                    self.eligible_structures.add(slot)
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
                },
            )
            return result
        finally:
            self.output_dir = previous

    return wrapped
