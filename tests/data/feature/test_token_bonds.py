"""Regress atom bonds that project onto the same Boltz-2 token pair."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem

from boltz.data import const
from boltz.data.feature.featurizerv2 import Boltz2Featurizer, process_token_features
from boltz.data.parse.schema import parse_boltz_schema
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import Input, TokenBondV2

SINGLE = const.bond_type_ids["SINGLE"] + 1
DOUBLE = const.bond_type_ids["DOUBLE"] + 1
COVALENT = const.bond_type_ids["COVALENT"] + 1


def _linked_inputs(tmp_path):
    # Use the same synthetic molecule as a modified residue and an atomized ligand.
    mol = Chem.MolFromSmiles("CC=O")
    conformer = Chem.Conformer(3)
    for i, name in enumerate(("CH3", "C", "O")):
        atom = mol.GetAtomWithIdx(i)
        atom.SetProp("name", name)
        atom.SetProp("leaving_atom", "0")
        conformer.SetAtomPosition(i, (float(i), float(i % 2), 0.0))
    mol.AddConformer(conformer)
    molecules = {"ACE": mol}
    schema = {
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": "G",
                    "msa": "empty",
                    "modifications": [{"position": 1, "ccd": "ACE"}],
                }
            },
            {"ligand": {"id": "B", "ccd": "ACE"}},
        ],
        "constraints": [
            {"bond": {"atom1": ["A", 1, "O"], "atom2": ["A", 1, "CH3"]}},
            {"bond": {"atom1": ["B", 1, "C"], "atom2": ["B", 1, "CH3"]}},
        ],
    }
    target = parse_boltz_schema(
        tmp_path / "links.yaml", schema, molecules, tmp_path, boltz_2=True
    )
    return Input(
        target.structure, {}, target.record, target.residue_constraints
    ), molecules


def _assert_planes(features, types):
    expected = torch.tensor(types, dtype=torch.long)
    torch.testing.assert_close(features["type_bonds"], expected)
    torch.testing.assert_close(
        features["token_bonds"], (expected != 0).float().unsqueeze(-1)
    )


def _assert_explicit_links(tmp_path):
    inputs, molecules = _linked_inputs(tmp_path)
    data = Boltz2Tokenizer().tokenize(inputs)
    rows = data.bonds.copy()
    atom_rows = inputs.structure.bonds.copy()
    assert rows.tolist()[-2:] == [(0, 0, COVALENT), (2, 1, COVALENT)]

    # Move explicit rows before ordinary rows, with and without a reversed duplicate.
    duplicated = np.array([(1, 2, COVALENT), *rows[::-1].tolist()], dtype=TokenBondV2)
    for bonds in (data.bonds, rows[::-1], duplicated):
        before = bonds.copy()
        with torch.random.fork_rng(devices=[]):
            features = Boltz2Featurizer().process(
                replace(data, bonds=bonds),
                np.random.default_rng(7),
                molecules,
                training=False,
                max_seqs=1,
            )
        _assert_planes(
            features,
            [
                [COVALENT, 0, 0, 0],
                [0, 0, COVALENT, 0],
                [0, COVALENT, 0, DOUBLE],
                [0, 0, DOUBLE, 0],
            ],
        )
        np.testing.assert_array_equal(bonds, before)
    np.testing.assert_array_equal(inputs.structure.bonds, atom_rows)


def test_explicit_links_win_after_parser_and_tokenizer(tmp_path):
    """Preserve diagonal and ligand links even if ordinary rows follow them."""
    _assert_explicit_links(tmp_path)


def test_ordinary_ace_label_survives_native_bond_order(tmp_path):
    """Match the supported ACE graph through the schema and tokenizer."""
    inputs, _ = _linked_inputs(tmp_path)
    structure = inputs.structure
    ordinary = structure.bonds[structure.bonds["type"] != COVALENT - 1]
    for raw_rows, row_types in (
        (ordinary, [SINGLE, DOUBLE]),
        (ordinary[::-1], [DOUBLE, SINGLE]),
    ):
        data = Boltz2Tokenizer().tokenize(
            replace(inputs, structure=replace(structure, bonds=raw_rows))
        )
        diagonal = (data.bonds["token_1"] == 0) & (data.bonds["token_2"] == 0)
        assert data.bonds["type"][diagonal].tolist() == row_types
        features = process_token_features(
            data,
            np.random.default_rng(7),
            inference_pocket_constraints=None,
            inference_contact_constraints=None,
        )
        _assert_planes(
            features,
            [
                [SINGLE, 0, 0, 0],
                [0, 0, SINGLE, 0],
                [0, SINGLE, 0, DOUBLE],
                [0, 0, DOUBLE, 0],
            ],
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_ordinary_last_write_with_crop_and_padding(tmp_path, reverse):
    """Keep the last ordinary type on a diagonal and a reversed token pair."""
    data = Boltz2Tokenizer().tokenize(_linked_inputs(tmp_path)[0])
    # Exercise the legacy fallback with a component outside the verified table.
    data.tokens["res_name"][0] = "UNK"
    rows = [(0, 0, SINGLE), (0, 0, DOUBLE), (3, 1, DOUBLE), (1, 3, SINGLE)]
    if reverse:
        rows.reverse()
    crop = replace(
        data, tokens=data.tokens[[0, 1, 3]], bonds=np.array(rows, dtype=TokenBondV2)
    )
    features = process_token_features(
        crop,
        np.random.default_rng(7),
        max_tokens=4,
        inference_pocket_constraints=None,
        inference_contact_constraints=None,
    )
    diagonal, pair = (SINGLE, DOUBLE) if reverse else (DOUBLE, SINGLE)
    _assert_planes(
        features, [[diagonal, 0, 0, 0], [0, 0, pair, 0], [0, pair, 0, 0], [0, 0, 0, 0]]
    )


def test_integrated_engine_preserves_explicit_links(tmp_path):
    """Install the actual engine bootstrap before exercising its featurizer."""
    program = r"""
import runpy
import sys
from pathlib import Path

from boltz.upstream.bootstrap import install
from boltz.upstream.contract import prepare

_, stock, detail = prepare()
install(stock)
assert "torch" not in sys.modules

from boltz.data.feature import featurizerv2

correction = next(c for c in detail["feature_corrections"] if c["id"] == "explicit-token-links-v1")
assert correction["function"] == f"{featurizerv2.process_token_features.__module__}.process_token_features"
assert Path(featurizerv2.__file__).resolve() == Path(detail["root"]) / correction["source"]
helpers = runpy.run_path(sys.argv[1])
helpers["_assert_explicit_links"](Path(sys.argv[2]))
"""
    subprocess.run(
        [sys.executable, "-c", program, str(Path(__file__).resolve()), str(tmp_path)],
        check=True,
        env={**os.environ, "BOLTZ2_OPT": "off"},
    )
