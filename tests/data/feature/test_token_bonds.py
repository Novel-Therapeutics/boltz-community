"""Boltz-2 token projection, including the legacy order dependence in #762."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
import torch
from rdkit import Chem

from boltz.data import const
from boltz.data.feature.featurizerv2 import Boltz2Featurizer, process_token_features
from boltz.data.parse.schema import parse_boltz_schema
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import Input, TokenBondV2


def _inputs(tmp_path, order=(0, 1, 2), links=False):
    # The same synthetic component as a modified residue and an atomized ligand.
    mol = Chem.MolFromSmiles("CC=O")
    conformer = Chem.Conformer(3)
    for i, name in enumerate(("CH3", "C", "O")):
        mol.GetAtomWithIdx(i).SetProp("name", name)
        mol.GetAtomWithIdx(i).SetProp("leaving_atom", "0")
        conformer.SetAtomPosition(i, (float(i), float(i % 2), 0.0))
    mol.AddConformer(conformer)
    molecules = {"ACE": Chem.RenumberAtoms(mol, order)}
    protein = {
        "id": "A",
        "sequence": "G",
        "msa": "empty",
        "modifications": [{"position": 1, "ccd": "ACE"}],
    }
    schema = {
        "sequences": [{"protein": protein}, {"ligand": {"id": "B", "ccd": "ACE"}}]
    }
    if links:
        schema["constraints"] = [
            {"bond": {"atom1": ["A", 1, "O"], "atom2": ["A", 1, "CH3"]}},
            {"bond": {"atom1": ["B", 1, "C"], "atom2": ["B", 1, "CH3"]}},
        ]
    target = parse_boltz_schema(
        tmp_path / "test.yaml", schema, molecules, tmp_path, boltz_2=True
    )
    return Input(
        target.structure, {}, target.record, target.residue_constraints
    ), molecules


def _features(data, **kwargs):
    return process_token_features(
        data,
        np.random.default_rng(7),
        inference_pocket_constraints=None,
        inference_contact_constraints=None,
        **kwargs,
    )


def _assert_planes(features, types):
    expected = torch.tensor(types, dtype=torch.long)
    torch.testing.assert_close(features["type_bonds"], expected)
    torch.testing.assert_close(
        features["token_bonds"], (expected != 0).float().unsqueeze(-1)
    )


@pytest.mark.parametrize(("reverse", "last"), [(False, 3), (True, 2)])
def test_full_featurizer_preserves_default_and_only_changes_bond_planes(
    tmp_path, reverse, last
):
    inputs, molecules = _inputs(tmp_path)
    if reverse:
        inputs = replace(
            inputs,
            structure=replace(
                inputs.structure, bonds=inputs.structure.bonds[::-1].copy()
            ),
        )
    data = Boltz2Tokenizer().tokenize(inputs)

    def run(**kwargs):
        with torch.random.fork_rng(devices=[]):
            return Boltz2Featurizer().process(
                data,
                np.random.default_rng(7),
                molecules,
                training=False,
                max_seqs=1,
                **kwargs,
            )

    legacy = run()
    corrected = run(corrected_token_bonds=True)
    expected = [[last, 0, 0, 0], [0, 0, 2, 0], [0, 2, 0, 3], [0, 0, 3, 0]]
    _assert_planes(legacy, expected)
    expected[0][0] = 0
    _assert_planes(corrected, expected)
    assert legacy.keys() == corrected.keys()
    for key in legacy.keys() - {"token_bonds", "type_bonds"}:
        torch.testing.assert_close(
            legacy[key], corrected[key], rtol=0, atol=0, equal_nan=True, msg=key
        )


def test_atom_renumbering_and_template_rows(tmp_path):
    for order in [(0, 1, 2), (2, 0, 1)]:
        inputs, _ = _inputs(tmp_path, order)
        structure = inputs.structure
        original = structure.bonds.copy()
        data = Boltz2Tokenizer().tokenize(replace(inputs, templates={"t": structure}))
        rows = data.bonds.copy()
        assert sorted(rows.tolist())[:2] == [(0, 0, 2), (0, 0, 3)]
        features = _features(data, corrected_token_bonds=True)
        np.testing.assert_array_equal(structure.bonds, original)
        np.testing.assert_array_equal(data.bonds, rows)
        np.testing.assert_array_equal(data.template_bonds["t"], rows)
        aligned = [0, *(np.argsort(order) + 1)]
        for key in ("token_bonds", "type_bonds"):
            features[key] = features[key][aligned][:, aligned]
        _assert_planes(
            features, [[0, 0, 0, 0], [0, 0, 2, 0], [0, 2, 0, 3], [0, 0, 3, 0]]
        )


def test_cropped_ligand_types_and_empty_projection(tmp_path):
    data = Boltz2Tokenizer().tokenize(_inputs(tmp_path)[0])
    for kind in range(len(const.bond_types) + 1):
        rows = [(3, 1, kind)] if kind else []
        crop = replace(
            data, tokens=data.tokens[1:], bonds=np.array(rows, dtype=TokenBondV2)
        )
        features = _features(crop, max_tokens=4, corrected_token_bonds=True)
        _assert_planes(
            features, [[0, 0, kind, 0], [0, 0, 0, 0], [kind, 0, 0, 0], [0, 0, 0, 0]]
        )


def test_explicit_links_win_even_when_reversed_or_duplicated(tmp_path):
    inputs, _ = _inputs(tmp_path, links=True)
    data = Boltz2Tokenizer().tokenize(inputs)
    expected = [[6, 0, 0, 0], [0, 0, 6, 0], [0, 6, 0, 3], [0, 0, 3, 0]]
    _assert_planes(_features(data, corrected_token_bonds=True), expected)
    # Explicit links first: legacy writes mask both, even with a reversed duplicate.
    rows = [(1, 2, 6), *data.bonds[::-1].tolist()]
    sample = replace(data, bonds=np.array(rows, dtype=TokenBondV2))
    _assert_planes(
        _features(sample), [[2, 0, 0, 0], [0, 0, 2, 0], [0, 2, 0, 3], [0, 0, 3, 0]]
    )
    _assert_planes(_features(sample, corrected_token_bonds=True), expected)


def test_ordinary_conflict_requires_explicit_link(tmp_path):
    data = Boltz2Tokenizer().tokenize(_inputs(tmp_path)[0])
    for rows in permutations([(1, 2, 2), (2, 1, 3)]):
        sample = replace(data, bonds=np.array(list(rows), dtype=TokenBondV2))
        with pytest.raises(ValueError, match="Conflicting bond types"):
            _features(sample, corrected_token_bonds=True)
    for rows in permutations([(1, 2, 2), (2, 1, 3), (2, 1, 6)]):
        linked = replace(data, bonds=np.array(list(rows), dtype=TokenBondV2))
        _assert_planes(
            _features(linked, corrected_token_bonds=True),
            [[0, 0, 0, 0], [0, 0, 6, 0], [0, 6, 0, 0], [0, 0, 0, 0]],
        )
