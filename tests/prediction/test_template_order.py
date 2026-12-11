"""Template assignment and template tensors across independent Python processes."""

import json
import multiprocessing
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from boltz.data.feature.featurizerv2 import process_template_features
from boltz.data.module.inferencev2 import load_input
from boltz.data.parse.yaml import parse_yaml
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import Record
from boltz.main import process_inputs
from boltz.prediction.provenance import Session, key
from boltz.upstream.output import record_output

from .test_provenance import setup_session
from .test_record_integration import TYROSINE_SMILES

_QUERY = ("Z", "M", "A")
_TEMPLATE = ("B1", "A1")
_TIED_QUERY = tuple((name, "A") for name in _QUERY)


def _write_input(
    path: Path,
    templates: list[dict],
    query: tuple[tuple[str, str], ...] = _TIED_QUERY,
    *,
    aromatic_ligand: bool = False,
) -> None:
    sequences = [
        {"protein": {"id": chain, "sequence": seq, "msa": "empty"}}
        for chain, seq in query
    ]
    if aromatic_ligand:
        sequences.append({"ligand": {"id": "L", "smiles": TYROSINE_SMILES}})
    path.write_text(
        yaml.safe_dump(
            {"version": 1, "sequences": sequences, "templates": templates},
            sort_keys=False,
        )
    )


def _fixture_pdb(root: Path) -> Path:
    fixture = runpy.run_path(
        str(Path(__file__).parents[1] / "data/parse/test_mmcif_parser.py")
    )["_DIMER_PDB"]
    atom_start = fixture.index("ATOM")
    header = fixture[:atom_start]
    a, b, end = fixture[atom_start:].split("TER\n")
    # Reverse parsed file order. The chains have distinct CA positions.
    first = root / "template.pdb"
    first.write_text(header + b + "TER\n" + a + "TER\n" + end)
    return first


def _mappings(record: Record) -> list[tuple[str, str]]:
    return [(item.query_chain, item.template_chain) for item in record.templates]


def _assert_preparation(root: Path, names: tuple[str, ...], workers: int) -> dict:
    expected = [("Z", "B1"), ("M", "A1")]
    inputs, kwargs = setup_session(root, threads=workers, names=names)
    fixture = _fixture_pdb(root)
    second = root / "other" / fixture.name
    second.parent.mkdir()
    second.write_text(fixture.read_text().replace("4.958", "7.958"))
    copied = root / "renamed-template.pdb"
    copied.write_bytes(fixture.read_bytes())
    for path in inputs:
        first = fixture if path == inputs[0] else copied
        implicit = {"pdb": str(first)}
        _write_input(
            path,
            [
                implicit,
                {
                    "pdb": str(second),
                    "chain_id": "A",
                    "template_id": "B1",
                    "force": True,
                    "threshold": 2,
                },
                implicit,
            ],
            aromatic_ligand=True,
        )

    with record_output(root, "batch") as output:
        session = Session(output)
        records = session.prepare(
            inputs if workers == 1 else inputs[::-1],
            process_inputs=process_inputs,
            kwargs=kwargs,
        ).records
        assert not session.errors
        assert {record.id for record in records} == set(names)
        assert len(set(session.prepared.values())) == 1
        receipts = []
        for record in records:
            assert _mappings(record) == [*expected, ("A", "B1"), *expected]
            receipt = json.loads(session.receipt("preparation", record.id).read_text())
            assert receipt["request"]["template_order"] == "ordered-candidates-v1"
            assert {
                file
                for file in receipt["artifacts"]
                if file.startswith("processed/templates/")
            } == {f"processed/templates/{record.id}_T/{i}.npz" for i in range(3)}
            receipts.append(receipt)
            processed = output / "processed"
            model_input = load_input(
                record,
                processed / "structures",
                processed / "msa",
                template_dir=processed / "templates",
            )
            data = Boltz2Tokenizer().tokenize(model_input)
            features = process_template_features(data, len(data.tokens))
            # Row 0 is the first multichain assignment, row 1 is the distinct
            # same-stem asset for chain A, and row 2 literally repeats row 0.
            torch.testing.assert_close(
                features["template_ca"][:, :3, 0],
                torch.tensor([[4.958, 1.458, 0], [0, 0, 7.958], [4.958, 1.458, 0]]),
            )
            torch.testing.assert_close(
                features["template_mask"][:, :3],
                torch.tensor([[1, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=torch.float32),
            )
            torch.testing.assert_close(
                features["visibility_ids"][:, :3],
                torch.tensor(
                    [[0, 0, -3], [-1, -2, 1], [2, 2, -3]], dtype=torch.float32
                ),
            )
            assert not torch.any(features["template_mask"][:, 3:])
            assert features["template_force"].tolist() == [False, True, False]
            assert features["template_force_threshold"].tolist() == [
                float("inf"),
                2.0,
                float("inf"),
            ]
            for name, values in features.items():
                if name != "visibility_ids":
                    torch.testing.assert_close(values[0], values[2], rtol=0, atol=0)
        for receipt in receipts[1:]:
            assert receipts[0]["audit"]["content"] == receipt["audit"]["content"]
            assert receipts[0]["scientific_sha256"] == receipt["scientific_sha256"]
        return {
            "prepared": session.prepared[names[0]],
            "request_science": receipts[0]["scientific_sha256"],
            "content": receipts[0]["audit"]["content"],
            "features": {
                name: values.tolist()
                for name, values in features.items()
                if name != "template_force_threshold"
            },
        }


def _exercise(root: Path, workers: int) -> None:
    # Force a fresh interpreter for preprocessing instead of inheriting a fork
    # parent's hash secret.
    multiprocessing.set_start_method("spawn")
    names = ("0", "a", "a_T") if workers == 1 else ("z_before", "2")
    evidence = _assert_preparation(root, names, workers)
    input_path = root / "direct.yaml"
    fixture = root / "template.pdb"
    mol_dir = root / "assets/mols"
    entry = {"pdb": str(fixture)}

    # All-alanine rectangular tie: two template columns for three query rows.
    _write_input(input_path, [entry])
    legacy = _mappings(parse_yaml(input_path, {}, mol_dir, boltz2=True).record)
    # Recreate the legacy candidate containers in this exact hash runtime.
    assert legacy == list(zip(list(set(_QUERY)), list(set(_TEMPLATE)), strict=False))

    cases = (
        ({"chain_id": ["A", "Z"]}, [("A", "B1"), ("Z", "A1")]),
        ({"template_id": ["A1"]}, [("Z", "A1")]),
        (
            {"chain_id": ["A", "Z"], "template_id": ["A1", "B1"]},
            [("A", "A1"), ("Z", "B1")],
        ),
    )
    for fields, associations in cases:
        _write_input(input_path, [{**entry, **fields}])
        ordered = parse_yaml(
            input_path, {}, mol_dir, boltz2=True, ordered_template_candidates=True
        )
        assert _mappings(ordered.record) == associations
        if "chain_id" in fields and "template_id" in fields:
            assert (
                _mappings(parse_yaml(input_path, {}, mol_dir, boltz2=True).record)
                == associations
            )

    # Unique global optimum crosses the columns in the ordered matrix.
    # Retain alanine for B, while chain A is glycine.
    text = fixture.read_text()
    a_start = text.index("TER\n") + len("TER\n")
    glycine = "".join(
        line.replace("ALA", "GLY")
        for line in text[a_start:].splitlines(keepends=True)
        if " CB " not in line
    )
    fixture.write_text(
        text[:a_start].replace("SEQRES   1 A    1  ALA", "SEQRES   1 A    1  GLY")
        + glycine
    )
    _write_input(input_path, [entry], query=(("Z", "G"), ("M", "A")))
    ordered = parse_yaml(
        input_path, {}, mol_dir, boltz2=True, ordered_template_candidates=True
    )
    assert _mappings(ordered.record) == [("Z", "A1"), ("M", "B1")]
    assert dict(
        _mappings(parse_yaml(input_path, {}, mol_dir, boltz2=True).record)
    ) == dict(_mappings(ordered.record))
    (root / "comparison.json").write_text(json.dumps({"legacy": legacy, **evidence}))


def _hash_seeds() -> tuple[str, str]:
    probe = f"print(sorted(zip(list(set({_QUERY!r})), list(set({_TEMPLATE!r})))))"
    first = None
    for value in range(1, 25):
        seed = str(value)
        order = subprocess.check_output(  # noqa: S603
            [sys.executable, "-c", probe],
            env={**os.environ, "PYTHONHASHSEED": seed},
            text=True,
        )
        if first is None:
            first = (seed, order)
        elif order != first[1]:
            return first[0], seed
    pytest.fail("Hash seed probes did not change the template fixture's set orders")


def test_template_order_across_hash_seeds_and_spawned_preparation(
    tmp_path: Path,
) -> None:
    """Compare parsed associations, private stages and real template tensors."""
    tests_dir = Path(__file__).resolve().parents[1]
    source_dir = tests_dir.parent / "src"
    paths = [str(source_dir), str(tests_dir)]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    comparison = []
    for workers, seed in enumerate(_hash_seeds(), start=1):
        root = tmp_path / str(workers)
        root.mkdir()
        result = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "prediction.test_template_order",
                str(root),
                str(workers),
            ],
            env={
                **os.environ,
                "PYTHONHASHSEED": seed,
                "PYTHONPATH": os.pathsep.join(paths),
            },
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        comparison.append(json.loads((root / "comparison.json").read_text()))

    # The fixture makes the uncorrected candidate-order choice observable.
    assert dict(comparison[0].pop("legacy")) != dict(comparison[1].pop("legacy"))
    assert comparison[0] == comparison[1]


def test_numeric_slot_binds_all_artifact_kinds_and_structure_request(
    tmp_path: Path,
) -> None:
    """A numeric outer label keeps its template and all other prepared content."""
    names = ("0", "renamed")
    inputs, kwargs = setup_session(tmp_path, names=names)
    template = _fixture_pdb(tmp_path)
    msa = tmp_path / "input.a3m"
    msa.write_text(">query\nAAA\n>one\nACA\n")
    for path in inputs:
        schema = yaml.safe_load(path.read_text())
        schema["sequences"][0]["protein"]["msa"] = str(msa)
        schema["templates"] = [
            {"pdb": str(template), "chain_id": "A", "template_id": "B1"}
        ]
        schema["constraints"] = [{"pocket": {"binder": "L", "contacts": [["A", 1]]}}]
        path.write_text(yaml.safe_dump(schema, sort_keys=False))
    checkpoint = tmp_path / "checkpoint-identity"
    checkpoint.write_bytes(b"synthetic identity only")

    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        records = session.prepare(
            inputs, process_inputs=process_inputs, kwargs=kwargs
        ).records
        assert not session.errors and [record.id for record in records] == list(names)
        first, second = [
            json.loads(session.receipt("preparation", name).read_text())
            for name in names
        ]
        content = first["audit"]["content"]
        assert content == second["audit"]["content"]
        assert first["scientific_sha256"] == second["scientific_sha256"]
        assert {name.split("/")[0] for name in content["artifacts"]} == {
            "constraints",
            "mols",
            "msa",
            "structures",
            "templates",
        }
        assert "templates/<slot>_T/0.npz" in content["artifacts"]
        assert all(record.affinity.chain_name == "L" for record in records)
        assert all(record.inference_options.pocket_constraints for record in records)
        _, context = session.phase(
            records,
            phase="structure",
            checkpoint=checkpoint,
            settings={"seed": 19},
            reporting={},
            runtime_facts={"backend": "cpu"},
        )
        assert not session.errors and set(context["requests"]) == set(names)
        first_request, second_request = (context["requests"][name] for name in names)
        assert first_request["preparation"] == second_request["preparation"]
        assert key(first_request) == key(second_request)


if __name__ == "__main__":
    _exercise(Path(sys.argv[1]), int(sys.argv[2]))
