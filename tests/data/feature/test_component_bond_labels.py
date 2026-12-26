"""Regress checkpoint-compatible Boltz-2 token diagonals on a frozen SEP graph."""

import hashlib
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from boltz.data import const
from boltz.data._component_bond_labels_v1 import COMPONENT_BOND_LABELS_V1
from boltz.data.feature.featurizerv2 import process_token_features
from boltz.data.types import AtomV2, BondV2, Chain, TokenBondV2, TokenV2

SINGLE = const.bond_type_ids["SINGLE"] + 1
DOUBLE = const.bond_type_ids["DOUBLE"] + 1
COVALENT = const.bond_type_ids["COVALENT"] + 1

# SEP.pkl d35b54bf81e85cbe5611eb6e02aada11ab2facc63b48b06df37ba401fc39984d
# Retained atom and bond order, with H and the leaving atom OXT omitted.
SEP_ATOMS = ("N", "CA", "CB", "OG", "C", "O", "P", "O1P", "O2P", "O3P")
SEP_EDGES = (
    ("N", "CA", SINGLE),
    ("CA", "CB", SINGLE),
    ("CA", "C", SINGLE),
    ("CB", "OG", SINGLE),
    ("OG", "P", SINGLE),
    ("C", "O", DOUBLE),
    ("P", "O1P", DOUBLE),
    ("P", "O2P", SINGLE),
    ("P", "O3P", SINGLE),
)


def _sep_crop(names=SEP_ATOMS, edges=SEP_EDGES):
    atoms = np.zeros(2 + len(names), dtype=AtomV2)
    atoms["name"] = ("CA", "CA", *names)
    atom_idx = {name: i for i, name in enumerate(names, start=2)}
    raw_bonds = np.array(
        [(0, 0, 2, 2, atom_idx[a], atom_idx[b], t - 1) for a, b, t in edges]
        + [(0, 0, 0, 2, 0, 2, SINGLE - 1)],
        dtype=BondV2,
    )
    tokens = np.zeros(3, dtype=TokenV2)
    tokens["token_idx"] = tokens["atom_idx"] = [0, 1, 2]
    tokens["res_idx"] = [0, 1, 2]
    tokens["atom_num"] = [1, 1, len(names)]
    tokens["res_name"] = ["GLY", "GLY", "SEP"]
    tokens["mol_type"] = const.chain_type_ids["PROTEIN"]
    tokens["modified"][2] = True
    return SimpleNamespace(
        tokens=tokens[[2, 0]],  # Noncontiguous original IDs, SEP at crop-local row 0.
        bonds=np.array(
            [(2, 2, t) for _, _, t in edges] + [(0, 2, SINGLE)], dtype=TokenBondV2
        ),
        structure=SimpleNamespace(
            atoms=atoms, bonds=raw_bonds, chains=np.zeros(0, dtype=Chain)
        ),
        record=None,
    )


def _assert_planes(data, diagonal):
    features = process_token_features(
        data,
        np.random.default_rng(7),
        max_tokens=3,
        inference_pocket_constraints=None,
        inference_contact_constraints=None,
    )
    expected = torch.tensor([[diagonal, SINGLE, 0], [SINGLE, 0, 0], [0, 0, 0]])
    torch.testing.assert_close(features["type_bonds"], expected)
    torch.testing.assert_close(
        features["token_bonds"], (expected != 0).float().unsqueeze(-1)
    )


def _assert_stable_sep():
    historical = _sep_crop()
    assert historical.bonds["type"][-2] == SINGLE
    _assert_planes(historical, SINGLE)
    reversed_edges = tuple((b, a, t) for a, b, t in reversed(SEP_EDGES))
    _assert_planes(_sep_crop(edges=reversed_edges), SINGLE)

    # End on a double bond to create a different legacy label, and repeat
    # that edge in reverse to exercise duplicate normalization.
    edges = (*SEP_EDGES[:5], *SEP_EDGES[6:], SEP_EDGES[5])
    reordered = _sep_crop(SEP_ATOMS[::-1], edges)
    assert reordered.bonds["type"][-2] == DOUBLE
    _assert_planes(reordered, SINGLE)
    permuted = _sep_crop(SEP_ATOMS[::-1], (*edges, ("O", "C", DOUBLE)))
    before = permuted.bonds.copy()
    atom_bonds = permuted.structure.bonds.copy()
    _assert_planes(permuted, SINGLE)
    np.testing.assert_array_equal(permuted.bonds, before)
    np.testing.assert_array_equal(permuted.structure.bonds, atom_bonds)

    # A token row list that already collapsed the duplicate also matches.
    permuted.bonds = np.delete(permuted.bonds, -2)
    _assert_planes(permuted, SINGLE)


def test_snapshot_graph_matches_after_permutations_and_crop():
    """Keep SEP's snapshot label when atom indexing and ordinary row order change."""
    _assert_stable_sep()


def test_explicit_still_wins_for_verified_component():
    """Keep a projected explicit bond even when it precedes a verified diagonal."""
    data = _sep_crop()
    data.bonds = np.array([(2, 2, COVALENT), *data.bonds.tolist()], dtype=TokenBondV2)
    data.structure.bonds = np.array(
        [(0, 0, 2, 2, 2, 7, COVALENT - 1), *data.structure.bonds.tolist()],
        dtype=BondV2,
    )
    _assert_planes(data, COVALENT)


@pytest.mark.parametrize(
    "problem",
    [
        "unknown_component",
        "nonpolymer",
        "unmodified",
        "missing_raw_bonds",
        "missing_token_fields",
        "empty_graph",
        "duplicate_name",
        "different_name",
        "bad_offset",
        "missing_edge",
        "wrong_edge_type",
        "missing_token_row",
        "extra_token_row",
        "wrong_token_type",
    ],
)
def test_ineligible_or_incomplete_graph_retains_legacy_last_write(problem):
    """A rich component code alone cannot override an inconsistent token diagonal."""
    edges = (*SEP_EDGES[:5], *SEP_EDGES[6:], SEP_EDGES[5])
    data = _sep_crop(edges=edges)
    if problem == "unknown_component":
        data.tokens["res_name"][0] = "NEW"
    elif problem == "nonpolymer":
        data.tokens["mol_type"][0] = const.chain_type_ids["NONPOLYMER"]
    elif problem == "unmodified":
        data.tokens["modified"][0] = False
    elif problem == "missing_raw_bonds":
        del data.structure.bonds
    elif problem == "missing_token_fields":
        data.tokens = data.tokens[
            [name for name in data.tokens.dtype.names if name != "res_name"]
        ]
    elif problem == "empty_graph":
        data.structure.bonds = data.structure.bonds[:0]
    elif problem == "duplicate_name":
        data.structure.atoms["name"][2] = "CA"
    elif problem == "different_name":
        data.structure.atoms["name"][2] = "N1"
    elif problem == "bad_offset":
        data.tokens["atom_idx"][0] += 1
    elif problem == "missing_edge":
        # Row counts of the partial raw and token graphs still agree.
        data.structure.bonds = data.structure.bonds[1:]
        data.bonds = data.bonds[1:]
    elif problem == "wrong_edge_type":
        data.structure.bonds["type"][0] = DOUBLE - 1
    elif problem == "missing_token_row":
        data.bonds = data.bonds[1:]
    elif problem == "extra_token_row":
        # Three double rows exceed the two raw edges, even though none are missing.
        data.bonds = np.append(data.bonds, data.bonds[-2:-1])
    elif problem == "wrong_token_type":
        data.bonds["type"][0] = DOUBLE
    _assert_planes(data, DOUBLE)


def test_label_table_generation_is_deterministic():
    """Pin the cohort and rendered source identity without loading molecule files."""
    root = Path(__file__).resolve().parents[3]
    generator = runpy.run_path(str(root / "scripts/generate_component_bond_labels.py"))
    labels = COMPONENT_BOND_LABELS_V1
    assert len(labels) == len(generator["CODES"]) == 63
    assert labels.keys() == set(generator["CODES"])
    source = generator["render"](dict(reversed(list(labels.items())))).encode("ascii")
    assert source == generator["OUTPUT"].read_bytes()
    assert hashlib.sha256(source).hexdigest() == (
        "59b79163d1b1ba4a28856b4366a3dbf5f8a5255d4634b0f6f0ae906710e99bd3"
    )


def test_component_labels_in_fresh_integrated_engine():
    """Run the same graph test after the engine installs the verified sources."""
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

correction = next(c for c in detail["feature_corrections"] if c["id"] == "component-bond-labels-v1")
assert correction["function"] == f"{featurizerv2.process_token_features.__module__}.process_token_features"
assert Path(featurizerv2.__file__).resolve() == Path(detail["root"]) / correction["source"]
runpy.run_path(sys.argv[1])["_assert_stable_sep"]()
"""
    subprocess.run(
        [sys.executable, "-c", program, str(Path(__file__).resolve())],
        check=True,
        env={**os.environ, "BOLTZ2_OPT": "off"},
    )
