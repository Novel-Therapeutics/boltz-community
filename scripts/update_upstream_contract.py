"""Refresh reviewed integrated-source identities after inspecting local changes.

Runtime activation verifies these hashes and never refreshes them itself.
The original numerical source pin is immutable under this command.
"""

import hashlib
import json
from pathlib import Path

import tomllib


def main():
    repository = Path(__file__).resolve().parents[1]
    fork = repository / "src/boltz"
    contract_path = fork / "upstream/contract.json"
    current = json.loads(contract_path.read_text())
    root = fork / "_anthropic_engine/engine"
    reference = fork / "_anthropic_engine/reference"
    package = repository / "src/boltz2_opt"

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    for relative, wanted in current["stock_files"].items():
        if digest(reference / relative) != wanted:
            raise ValueError(f"Reference numerical implementation changed: {relative}")
    current["fork_version"] = tomllib.loads(
        (repository / "pyproject.toml").read_text()
    )["project"]["version"]
    current["engine_files"] = {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    }
    current["engine_package_files"] = {
        path.name: digest(path) for path in sorted(package.iterdir()) if path.is_file()
    }
    current["fork_files"] = {
        path.relative_to(fork).as_posix(): digest(path)
        for path in sorted(fork.rglob("*.py"))
    }
    current["engine_adjustments"] = [
        "Native package CLI delegates to the integrated fork launcher.",
        "Installed engine assets and pyproject resolve inside this distribution.",
        "Source proof identifies the fork and packaged numerical modules separately.",
        "The reference numerical modules, core pin, flags, profiles and kernels are preserved; input corrections are declared separately.",
        "CSV parsing preserves sequence text and default key NA rules, retaining original engine deduplication.",
        "Worker failure accounting handles the fork writer's skipped-batch exception.",
        "Overlapped output preserves the fork's optional confidence and structure checks.",
        "The engine reserves its output root before either prediction route launches.",
        "The worker keeps named failures distinct from complete output files.",
        "The off route accounts for named writer failures without abandoning successful records.",
        "The Python 3.14 runtime upgrade removes legacy PyTorch autocast fallbacks and preserves numerical pins.",
        "Source- and runtime-scoped sm_120 admission retains exact kernel bit checks; the fused OPM default uses a smaller shared-memory tile.",
        "On sm_120 the exact triangle block keeps the stock narrow bias projection while retaining fused Q/K/V/gate projections and epilogue.",
        "MSA deletion features use the reviewed msa-deletions-v1 derivative of reference pairing in all engine modes and affinity.",
    ]
    current["feature_corrections"] = [
        {
            "id": "msa-deletions-v1",
            "function": "boltz.data.feature.featurizerv2.construct_paired_msa",
            "source": "upstream/msa_features.py",
            "upstream_pr": "https://github.com/jwohlwend/boltz/pull/734",
        },
        {
            "id": "csv-sequence-text-v1",
            "function": "boltz.data.parse.csv.parse_csv",
            "source": "data/parse/csv.py",
            "upstream_pr": "https://github.com/jwohlwend/boltz/pull/735",
        },
        {
            "id": "explicit-token-links-v1",
            "function": "boltz.data.feature.featurizerv2.process_token_features",
            "source": "data/feature/featurizerv2.py",
            "upstream_pr": "https://github.com/jwohlwend/boltz/pull/763",
        },
        {
            "id": "component-bond-labels-v1",
            "function": "boltz.data.feature.featurizerv2.process_token_features",
            "source": "data/feature/featurizerv2.py",
            "upstream_issue": "https://github.com/jwohlwend/boltz/issues/762",
        },
    ]
    contract_path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    print("Recorded integrated engine, assets and fork source identities")


if __name__ == "__main__":
    main()
