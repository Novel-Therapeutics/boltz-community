"""Real ETKDG normal/fallback paths and input-associated scientific identities."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from boltz.data.parse.fasta import parse_fasta
from boltz.data.parse.schema import compute_3d_conformer
from boltz.data.parse.yaml import parse_yaml
from boltz.prediction.provenance import input_content
from boltz.prediction.seeding import EMBEDDING_SEED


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
