"""Real ETKDG normal/fallback paths and input-associated scientific identities."""

import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from boltz.data.parse.fasta import parse_fasta
from boltz.data.parse.schema import compute_3d_conformer
from boltz.data.parse.yaml import parse_yaml
from boltz.main import process_inputs
from boltz.prediction.provenance import Session, digest, input_content
from boltz.prediction.seeding import EMBEDDING_SEED
from boltz.upstream.output import record_output
from .test_provenance import setup_session
from .test_template_order import _fixture_pdb


@pytest.mark.parametrize("fallback", [False, True])
def test_real_etkdg_normal_and_fallback_reproduce_conformers(monkeypatch, fallback):
    embed = AllChem.EmbedMolecule

    def normal_or_fallback(molecule, options):
        if fallback and not options.useRandomCoords:
            return -1
        return embed(molecule, options)

    monkeypatch.setattr(AllChem, "EmbedMolecule", normal_or_fallback)
    positions = []
    for _ in range(2):
        molecule = Chem.AddHs(Chem.MolFromSmiles("CC(O)CCN"))
        assert compute_3d_conformer(molecule, embedding_seed=EMBEDDING_SEED)
        positions.append(molecule.GetConformer().GetPositions())
    np.testing.assert_array_equal(*positions)


def test_yaml_and_fasta_forward_the_preparation_seed(tmp_path):
    fasta = tmp_path / "first.fasta"
    yaml = tmp_path / "renamed.yaml"
    fasta.write_text(">L|smiles\nCC(O)CCN\n")
    yaml.write_text(
        "version: 1\nsequences:\n  - ligand:\n      id: L\n      smiles: CC(O)CCN\n"
    )
    targets = [
        parser(path, {}, tmp_path, True, embedding_seed=EMBEDDING_SEED)
        for parser, path in ((parse_fasta, fasta), (parse_yaml, yaml))
    ]
    left, right = [
        next(iter(target.extra_mols.values())).GetConformer().GetPositions()
        for target in targets
    ]
    np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("format", ["yaml", "fasta"])
def test_input_relative_assets_are_content_associations(tmp_path, format):
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    (first / "a.a3m").write_text(">query\nAAA\n")
    (second / "different.a3m").write_bytes((first / "a.a3m").read_bytes())
    paths = []
    for folder, msa_name in ((first, "a.a3m"), (second, "different.a3m")):
        path = folder / ("input." + format)
        text = (
            f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: AAA\n      msa: {msa_name}\n"
            if format == "yaml"
            else f">A|protein|{msa_name} description ignored by parser\nAAA\n"
        )
        path.write_text(text)
        paths.append(path)
    assert input_content(paths[0]) == input_content(paths[1])


def test_yaml_msa_and_template_asset_markers(tmp_path, monkeypatch):
    inputs, kwargs = setup_session(tmp_path, names=("generated", "custom"))
    source = _fixture_pdb(tmp_path)
    a3m = tmp_path / "existing.a3m"
    a3m.write_text(">query\nAAA\n>one\nACA\n")
    (tmp_path / "auto").symlink_to(a3m.name)
    for path, msa in zip(inputs, ("", "auto"), strict=True):
        schema = yaml.safe_load(path.read_text())
        schema["sequences"][0]["protein"]["msa"] = msa
        schema["templates"] = [{"pdb": source.name}]
        path.write_text(yaml.safe_dump(schema, sort_keys=False))
    generated, custom = [input_content(path)["content"] for path in inputs]
    assert generated["sequences"][0]["protein"]["msa"] == ""
    assert custom["sequences"][0]["protein"]["msa"] == {
        "type": ".a3m",
        "sha256": digest(a3m),
    }

    generated_calls = []

    def local_msa(*, msa_dir, data, **_):
        generated_calls.append(data)
        for name, sequence in data.items():
            (msa_dir / f"{name}.csv").write_text(f"sequence,key\n{sequence},0\n")

    monkeypatch.setattr("boltz.main.compute_msa", local_msa)
    with record_output(tmp_path, "batch") as root:
        session = Session(root)
        records = session.prepare(
            inputs,
            process_inputs=process_inputs,
            kwargs={**kwargs, "use_msa_server": True},
        ).records
        assert not session.errors and {record.id for record in records} == {
            "generated",
            "custom",
        }
        assert generated_calls == [{"generated_0": "AAA"}]
        assert all(
            record.chains[0].msa_id.startswith(f"{record.id}_M/") for record in records
        )

    # Sentinel-looking names in template fields always denote real assets.
    extensionless = tmp_path / "literal" / "auto"
    extensionless.parent.mkdir()
    extensionless.write_bytes(b"synthetic CIF content for request identity")
    identity_input = extensionless.with_name("example.yaml")
    identity_input.write_text("templates:\n  - cif: auto\n")
    assert input_content(identity_input)["content"]["templates"][0]["cif"] == {
        "type": "",
        "sha256": digest(extensionless),
    }
