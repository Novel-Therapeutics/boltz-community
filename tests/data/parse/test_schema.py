"""Tests for boltz.data.parse.schema — atom naming, chirality, and leaving atoms."""

import logging
import re
import textwrap
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from boltz.data.types import StructureV2


def _parse_ligand_smiles(smiles: str) -> StructureV2:
    """Run a SMILES string through the full production parse path."""
    from boltz.data.parse.schema import parse_boltz_schema

    schema = {
        "version": 1,
        "sequences": [
            {"ligand": {"id": "L1", "smiles": smiles}},
        ],
    }
    target = parse_boltz_schema(Path("test.yaml"), schema, ccd={}, boltz_2=True)
    return target.structure


def _mock_residue_mol(res_name, _mols, _moldir):
    """Build a small reference residue mol with atom-name properties."""
    from boltz.data import const

    mol = Chem.RWMol()
    coords = []
    for atom_name in const.ref_atoms[res_name]:
        if atom_name.startswith("N"):
            atomic_num = 7
        elif atom_name.startswith("O"):
            atomic_num = 8
        elif atom_name.startswith("S"):
            atomic_num = 16
        elif atom_name.startswith("P"):
            atomic_num = 15
        else:
            atomic_num = 6
        idx = mol.AddAtom(Chem.Atom(atomic_num))
        mol.GetAtomWithIdx(idx).SetProp("name", atom_name)
        coords.append((float(idx), 0.0, 0.0))
        if idx > 0:
            mol.AddBond(idx - 1, idx, Chem.BondType.SINGLE)

    mol = mol.GetMol()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for idx, (x, y, z) in enumerate(coords):
        conformer.SetAtomPosition(idx, (x, y, z))
    mol.AddConformer(conformer)
    return mol


def _make_named_mol(atom_specs, bonds):
    """Build a small CCD-like molecule with named heavy atoms."""
    mol = Chem.RWMol()
    for atom_name, atomic_num in atom_specs:
        idx = mol.AddAtom(Chem.Atom(atomic_num))
        atom = mol.GetAtomWithIdx(idx)
        atom.SetProp("name", atom_name)
        atom.SetProp("leaving_atom", "0")
    for idx_1, idx_2, bond_type in bonds:
        mol.AddBond(idx_1, idx_2, bond_type)

    mol = mol.GetMol()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for idx in range(mol.GetNumAtoms()):
        conformer.SetAtomPosition(idx, (float(idx), 0.0, 0.0))
    mol.AddConformer(conformer)
    return mol


def _build_atom_id_map(structure):
    """Map (residue index, atom name) to atom table index."""
    return {
        (int(res["res_idx"]), str(atom["name"])): atom_idx
        for res in structure.residues
        for atom_idx, atom in enumerate(
            structure.atoms[
                int(res["atom_idx"]) : int(res["atom_idx"] + res["atom_num"])
            ],
            start=int(res["atom_idx"]),
        )
    }


class TestAtomNaming:
    """Per-element sequential naming must stay within the 4-char PDB limit.

    The naming scheme uses ELEMENT + sequential_number (e.g. C1, BR1),
    ensuring names stay within 4 characters even for large molecules.
    """

    @pytest.fixture(autouse=True)
    def _check_schema_deps(self):
        """Skip all tests if parse_boltz_schema deps are missing."""
        try:
            from boltz.data.parse.schema import parse_boltz_schema  # noqa: F401
        except ImportError as e:
            pytest.skip(f"Cannot import parse_boltz_schema: {e}")

    def test_large_molecule_no_overflow(self):
        """No atom name exceeds 4 chars for large molecules."""
        smiles = "Br" + "C" * 50
        structure = _parse_ligand_smiles(smiles)

        for atom in structure.atoms:
            name = str(atom["name"])
            assert len(name) <= 4, f"Name '{name}' exceeds 4 chars"

    def test_names_are_unique(self):
        """All atom names must be unique within a molecule."""
        smiles = "Br" + "C" * 50
        structure = _parse_ligand_smiles(smiles)

        names = [str(a["name"]) for a in structure.atoms]
        assert len(names) == len(set(names)), (
            f"Duplicate atom names: {[n for n in names if names.count(n) > 1]}"
        )

    def test_names_are_per_element_sequential(self):
        """Atom names follow ELEMENT + sequential_number pattern."""
        smiles = "Br" + "C" * 50
        structure = _parse_ligand_smiles(smiles)

        for atom in structure.atoms:
            name = str(atom["name"])
            assert re.match(r"^[A-Z]{1,2}\d+$", name), (
                f"Name '{name}' doesn't match ELEMENT+NUMBER pattern"
            )

    def test_element_field_matches_name(self):
        """Stored element field is consistent with the atom name prefix."""
        smiles = "Br" + "C" * 50
        structure = _parse_ligand_smiles(smiles)
        periodic_table = Chem.GetPeriodicTable()

        for atom in structure.atoms:
            name = str(atom["name"])
            element_num = atom["element"].item()
            symbol = periodic_table.GetElementSymbol(element_num).upper()
            assert name.startswith(symbol), (
                f"Name '{name}' should start with '{symbol}' (Z={element_num})"
            )

    def test_small_molecule(self):
        """Small molecules (e.g. aspirin) get valid names."""
        smiles = "CC(=O)Oc1ccccc1C(=O)O"
        structure = _parse_ligand_smiles(smiles)

        for atom in structure.atoms:
            name = str(atom["name"])
            assert 2 <= len(name) <= 4, f"Name '{name}' has invalid length"

    def test_chlorine_in_large_molecule(self):
        """2-char elements don't overflow in large molecules."""
        smiles = "Cl" + "C" * 60 + "Cl"
        structure = _parse_ligand_smiles(smiles)

        for atom in structure.atoms:
            name = str(atom["name"])
            assert len(name) <= 4, f"Name '{name}' exceeds 4 chars"

    def test_old_scheme_would_overflow(self):
        """Demonstrate that a naive global-rank naming scheme overflows."""
        smiles = "Br" + "C" * 50
        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)
        canonical_order = AllChem.CanonicalRankAtoms(mol)

        overflow_found = False
        for atom, can_idx in zip(mol.GetAtoms(), canonical_order):
            old_name = atom.GetSymbol().upper() + str(can_idx + 1)
            if len(old_name) > 4:
                overflow_found = True
                break

        assert overflow_found, (
            "Expected naive naming scheme to overflow for this molecule"
        )


class TestChiralConstraints:
    """compute_chiral_atom_constraints must detect chiral centers."""

    @pytest.fixture(autouse=True)
    def _check_deps(self):
        """Skip if schema deps are missing."""
        try:
            from boltz.data.parse.schema import (
                compute_chiral_atom_constraints,  # noqa: F401
            )
        except ImportError as e:
            pytest.skip(f"Cannot import schema: {e}")

    def test_finds_chiral_center_in_alanine(self):
        """L-Alanine has one chiral center — must produce at least one constraint."""
        from boltz.data.parse.schema import compute_chiral_atom_constraints

        mol = Chem.MolFromSmiles("N[C@@H](C)C(=O)O")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)

        idx_map = {i: i for i in range(mol.GetNumAtoms())}

        constraints = compute_chiral_atom_constraints(mol, idx_map)
        assert len(constraints) > 0, (
            "Expected chiral constraints for L-Alanine, got none"
        )

    @pytest.mark.parametrize(
        "module",
        ["boltz.data.parse.schema", "boltz.data.parse.mmcif_with_constraints"],
    )
    @pytest.mark.parametrize(
        "lone_pair,implicit_h",
        [
            ("C[S@+](CC)CCO", "C[C@H](CC)CCO"),
            ("C[S@@+](CC)CCO", "C[C@@H](CC)CCO"),
            ("C[P@](CC)CCC", "C[C@H](CC)CCC"),
            ("C[P@@](CC)CCC", "C[C@@H](CC)CCC"),
            ("C[S@](=O)CC", "C[C@H](O)CC"),
            ("C[S@@](=O)CC", "C[C@@H](O)CC"),
        ],
    )
    def test_lone_pair_centre_matches_implicit_h_centre(
        self, module, lone_pair, implicit_h
    ):
        """A lone pair counts like an implicit H in SMILES, so the same chirality
        symbol and neighbour order must give the same constraint (same atoms, same
        is_r) for a three-coordinate S/P centre as for the carbon analogue."""
        import importlib

        compute = importlib.import_module(module).compute_chiral_atom_constraints

        def constraints(smiles):
            mol = Chem.MolFromSmiles(smiles)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            idx_map = {i: i for i in range(mol.GetNumAtoms())}
            return [c for c in compute(mol, idx_map) if c.is_reference]

        got, want = constraints(lone_pair), constraints(implicit_h)
        assert len(got) == len(want) == 1
        assert got[0].atom_idxs == want[0].atom_idxs
        assert got[0].is_r == want[0].is_r

    @pytest.mark.parametrize(
        "module",
        ["boltz.data.parse.schema", "boltz.data.parse.mmcif_with_constraints"],
    )
    @pytest.mark.parametrize(
        "smiles",
        [
            "C[N@]1CC1C",
            "C[As@](CC)CCC",
            "C[Se@+](CC)CCO",
            "C[P@+](CC)CCC",
            "C[C@H](CC)CCO",
            "C[S@](=O)(=N)CC",
            "C[P@](=O)(CC)CCC",
        ],
    )
    def test_other_centres_keep_the_legacy_code(self, module, smiles):
        """Centres outside the supported S/P set are not reinterpreted."""
        import importlib

        compute = importlib.import_module(module).compute_chiral_atom_constraints
        mol = Chem.MolFromSmiles(smiles)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        (centre, code), *_ = Chem.FindMolChiralCenters(mol, includeUnassigned=False)
        idx_map = {i: i for i in range(mol.GetNumAtoms())}
        ref = [
            c
            for c in compute(mol, idx_map)
            if c.is_reference and c.atom_idxs[3] == centre
        ]
        assert len(ref) == 1
        assert ref[0].is_r == (code == "R")

    def test_no_constraints_for_achiral(self):
        """Glycine (no chiral center) produces no constraints."""
        from boltz.data.parse.schema import compute_chiral_atom_constraints

        mol = Chem.MolFromSmiles("NCC(=O)O")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)

        idx_map = {i: i for i in range(mol.GetNumAtoms())}

        constraints = compute_chiral_atom_constraints(mol, idx_map)
        assert len(constraints) == 0


class TestLeavingAtoms:
    """parse_ccd_residue must respect drop_leaving_atoms for multi-CCD ligands."""

    @pytest.fixture(autouse=True)
    def _check_deps(self):
        """Skip if schema deps are missing."""
        try:
            from boltz.data.parse.schema import parse_ccd_residue  # noqa: F401
        except ImportError as e:
            pytest.skip(f"Cannot import schema: {e}")

    @staticmethod
    def _make_mol_with_leaving_atoms():
        """Build a 3-heavy-atom mol with name/leaving_atom props (mimics CCD).

        Returns a molecule with 3 carbons: C1 (not leaving), C2 (not leaving),
        C3 (leaving atom=1).
        """
        mol = Chem.RWMol()
        for i in range(3):
            idx = mol.AddAtom(Chem.Atom(6))
            mol.GetAtomWithIdx(idx).SetProp("name", f"C{i+1}")
            mol.GetAtomWithIdx(idx).SetProp(
                "leaving_atom", "1" if i == 2 else "0"
            )
        mol.AddBond(0, 1, Chem.BondType.SINGLE)
        mol.AddBond(1, 2, Chem.BondType.SINGLE)
        mol = mol.GetMol()

        conf = Chem.Conformer(3)
        for i in range(3):
            conf.SetAtomPosition(i, (float(i), 0.0, 0.0))
        mol.AddConformer(conf, assignId=True)
        return mol

    def test_keeps_all_atoms_when_disabled(self):
        """drop_leaving_atoms=False preserves all atoms."""
        from boltz.data.parse.schema import parse_ccd_residue

        mol = self._make_mol_with_leaving_atoms()
        residue = parse_ccd_residue("TST", mol, 0, drop_leaving_atoms=False)

        assert residue is not None
        assert len(residue.atoms) == 3

    def test_drops_leaving_atoms_when_enabled(self):
        """drop_leaving_atoms=True removes atoms marked as leaving."""
        from boltz.data.parse.schema import parse_ccd_residue

        mol = self._make_mol_with_leaving_atoms()
        residue_all = parse_ccd_residue("TST", mol, 0, drop_leaving_atoms=False)
        residue_trimmed = parse_ccd_residue("TST", mol, 0, drop_leaving_atoms=True)

        assert residue_all is not None
        assert residue_trimmed is not None
        assert len(residue_trimmed.atoms) < len(residue_all.atoms), (
            f"Expected fewer atoms with drop_leaving_atoms=True: "
            f"got {len(residue_trimmed.atoms)} vs {len(residue_all.atoms)}"
        )

    def test_multi_ccd_schema_path(self):
        """parse_boltz_schema with multi-CCD ligand drops leaving atoms."""
        from unittest.mock import patch

        from boltz.data.parse.schema import parse_boltz_schema

        mol = self._make_mol_with_leaving_atoms()
        ccd = {"TS1": mol, "TS2": mol}

        schema = {
            "version": 1,
            "sequences": [
                {"ligand": {"id": "L1", "ccd": ["TS1", "TS2"]}},
            ],
        }

        # Spy on parse_ccd_residue to verify drop_leaving_atoms=True
        calls = []
        original = __import__(
            "boltz.data.parse.schema", fromlist=["parse_ccd_residue"]
        ).parse_ccd_residue

        def spy(*args, **kwargs):
            calls.append(kwargs if kwargs else {"drop_leaving_atoms": args[3] if len(args) > 3 else False})
            return original(*args, **kwargs)

        with patch("boltz.data.parse.schema.parse_ccd_residue", side_effect=spy):
            parse_boltz_schema(Path("test.yaml"), schema, ccd=ccd, boltz_2=True)

        # Both CCD codes should have been parsed with drop_leaving_atoms=True
        assert len(calls) == 2
        for call in calls:
            assert call.get("drop_leaving_atoms", False) is True


class TestExplicitBondConstraints:
    """User-provided bonds should survive as graph and geometry constraints."""

    @pytest.fixture(autouse=True)
    def _check_deps(self):
        """Skip if parser deps are missing."""
        try:
            from boltz.data.parse.schema import parse_boltz_schema  # noqa: F401
        except ImportError as e:
            pytest.skip(f"Cannot import parse_boltz_schema: {e}")

    def test_modified_residue_bond_adds_geometry_bound(self, tmp_path):
        """Cross-residue bond constraints should get a bond-length bound."""
        from boltz.data import const
        from boltz.data.parse.schema import (
            _estimate_covalent_bond_length_with_fallback,
            parse_boltz_schema,
        )

        ace = _make_named_mol(
            [("C", 6), ("O", 8), ("CH3", 6)],
            [(0, 1, Chem.BondType.DOUBLE), (0, 2, Chem.BondType.SINGLE)],
        )
        cy3 = _make_named_mol(
            [("N", 7), ("CA", 6), ("C", 6), ("O", 8), ("CB", 6), ("SG", 16)],
            [
                (0, 1, Chem.BondType.SINGLE),
                (1, 2, Chem.BondType.SINGLE),
                (1, 4, Chem.BondType.SINGLE),
                (2, 3, Chem.BondType.DOUBLE),
                (4, 5, Chem.BondType.SINGLE),
            ],
        )
        schema = {
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "B",
                        "sequence": "GC",
                        "modifications": [
                            {"position": 1, "ccd": "ACE"},
                            {"position": 2, "ccd": "CY3"},
                        ],
                    }
                },
            ],
            "constraints": [
                {
                    "bond": {
                        "atom1": ["B", 1, "CH3"],
                        "atom2": ["B", 2, "SG"],
                    }
                }
            ],
        }

        target = parse_boltz_schema(
            Path("issue675.yaml"),
            schema,
            ccd={"ACE": ace, "CY3": cy3},
            mol_dir=tmp_path,
            boltz_2=True,
        )
        structure = target.structure
        atom_ids = _build_atom_id_map(structure)
        ch3 = atom_ids[(0, "CH3")]
        sg = atom_ids[(1, "SG")]

        matching_bonds = [
            bond
            for bond in structure.bonds
            if {int(bond["atom_1"]), int(bond["atom_2"])} == {ch3, sg}
        ]
        assert len(matching_bonds) == 1
        assert int(matching_bonds[0]["type"]) == const.bond_type_ids["COVALENT"]

        bounds = target.residue_constraints.rdkit_bounds_constraints
        matching_bounds = [
            bound
            for bound in bounds
            if set(map(int, bound["atom_idxs"])) == {ch3, sg}
        ]
        assert len(matching_bounds) == 1
        assert bool(matching_bounds[0]["is_bond"])
        assert not bool(matching_bounds[0]["is_angle"])
        expected, used_fallback = _estimate_covalent_bond_length_with_fallback(
            6, 16
        )
        assert not used_fallback
        assert matching_bounds[0]["lower_bound"] == pytest.approx(
            expected - 0.05,
            abs=1e-3,
        )
        assert matching_bounds[0]["upper_bound"] == pytest.approx(
            expected + 0.05,
            abs=1e-3,
        )

    def test_unknown_bond_atom_raises_valueerror(self, tmp_path):
        """Bond constraints should report typos as ValueError."""
        from boltz.data.parse.schema import parse_boltz_schema

        ace = _make_named_mol(
            [("C", 6), ("O", 8), ("CH3", 6)],
            [(0, 1, Chem.BondType.DOUBLE), (0, 2, Chem.BondType.SINGLE)],
        )
        schema = {
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "B",
                        "sequence": "G",
                        "modifications": [{"position": 1, "ccd": "ACE"}],
                    }
                },
            ],
            "constraints": [
                {"bond": {"atom1": ["B", 1, "CH3"], "atom2": ["B", 1, "NOPE"]}}
            ],
        }

        with pytest.raises(ValueError, match="unknown atom"):
            parse_boltz_schema(
                Path("bad_bond.yaml"),
                schema,
                ccd={"ACE": ace},
                mol_dir=tmp_path,
                boltz_2=True,
            )

    def test_boltz2_self_link_is_rejected_during_input_validation(self, tmp_path):
        """Self-links must fail during parsing for skip_bad_inputs to handle them."""
        from boltz.data.parse.schema import parse_boltz_schema

        schema = {
            "sequences": [{"ligand": {"id": "A", "ccd": "CAR"}}],
            "constraints": [
                {"bond": {"atom1": ["A", 1, "C1"], "atom2": ["A", 1, "C1"]}}
            ],
        }
        carbon = _make_named_mol([("C1", 6)], [])
        with pytest.raises(ValueError, match="two distinct atoms"):
            parse_boltz_schema(
                tmp_path / "self_link.yaml",
                schema,
                ccd={"CAR": carbon},
                mol_dir=tmp_path,
                boltz_2=True,
            )

    def test_unknown_element_bond_uses_fallback_bound(self, tmp_path, caplog):
        """Unknown covalent radii should fall back to a generic bond length."""
        from boltz.data.parse.schema import parse_boltz_schema

        caplog.set_level(logging.WARNING, logger="boltz.data.parse.schema")
        dummy = _make_named_mol([("DU", 0)], [])
        carbon = _make_named_mol([("C1", 6)], [])
        schema = {
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "B",
                        "sequence": "GC",
                        "modifications": [
                            {"position": 1, "ccd": "DUM"},
                            {"position": 2, "ccd": "CAR"},
                        ],
                    }
                },
            ],
            "constraints": [
                {"bond": {"atom1": ["B", 1, "DU"], "atom2": ["B", 2, "C1"]}}
            ],
        }

        target = parse_boltz_schema(
            Path("unknown_element.yaml"),
            schema,
            ccd={"DUM": dummy, "CAR": carbon},
            mol_dir=tmp_path,
            boltz_2=True,
        )

        structure = target.structure
        atom_ids = _build_atom_id_map(structure)
        du = atom_ids[(0, "DU")]
        c1 = atom_ids[(1, "C1")]
        bounds = target.residue_constraints.rdkit_bounds_constraints
        fallback_bounds = [
            bound
            for bound in bounds
            if set(map(int, bound["atom_idxs"])) == {du, c1}
        ]
        assert len(fallback_bounds) == 1
        assert fallback_bounds[0]["lower_bound"] == pytest.approx(1.5, abs=1e-3)
        assert fallback_bounds[0]["upper_bound"] == pytest.approx(2.5, abs=1e-3)
        assert any(
            "Using fallback covalent bond length for explicit bond DU-C1"
            in record.message
            for record in caplog.records
        )


class TestTemplatePaths:
    """Template paths should be resolved relative to the YAML file."""

    @pytest.fixture(autouse=True)
    def _check_deps(self):
        """Skip if parser deps are missing."""
        try:
            from boltz.data.parse.yaml import parse_yaml  # noqa: F401
        except ImportError as e:
            pytest.skip(f"Cannot import parse_yaml: {e}")

    @staticmethod
    def _write_template_pdb(path: Path) -> None:
        """Write a minimal atom-only PDB that parses as a protein template."""
        path.write_text(
            """\
ATOM      1  N   ALA A   1      11.104  13.207  14.101  1.00 20.00           N
ATOM      2  CA  ALA A   1      12.560  13.207  14.101  1.00 20.00           C
ATOM      3  C   ALA A   1      13.000  14.500  14.800  1.00 20.00           C
ATOM      4  O   ALA A   1      12.300  15.500  14.700  1.00 20.00           O
ATOM      5  CB  ALA A   1      13.100  12.000  14.900  1.00 20.00           C
TER
END
"""
        )

    def test_relative_template_pdb_path_uses_yaml_parent(self, tmp_path, monkeypatch):
        """Template PDB paths should not depend on the current working directory."""
        from boltz.data.parse.yaml import parse_yaml

        input_dir = tmp_path / "inputs"
        input_dir.mkdir()
        template_path = input_dir / "template.pdb"
        yaml_path = input_dir / "input.yaml"
        self._write_template_pdb(template_path)
        yaml_path.write_text(
            textwrap.dedent(
                """\
                version: 1
                sequences:
                  - protein:
                      id: A
                      sequence: A
                      msa: empty
                templates:
                  - pdb: ./template.pdb
                    chain_id: A
                """
            )
        )

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("boltz.data.parse.schema.get_mol", _mock_residue_mol)
        monkeypatch.setattr("boltz.data.parse.mmcif.get_mol", _mock_residue_mol)

        target = parse_yaml(yaml_path, ccd={}, mol_dir=tmp_path, boltz2=True)

        assert len(target.record.templates or []) == 1
        assert list(target.templates or {}) == ["template"]

    @pytest.mark.parametrize("file_format", ["pdb", "cif"])
    def test_template_interfaces_remain_disabled(
        self, tmp_path, monkeypatch, file_format
    ):
        """Real template parsing preserves the opt-out even for contacting chains."""
        from boltz.data.parse import schema

        from .test_mmcif_parser import _make_ala_mol, _write_dimer_files

        path = _write_dimer_files(tmp_path)[file_format]
        parser_name = "parse_pdb" if file_format == "pdb" else "parse_mmcif"
        parser = getattr(schema, parser_name)
        captured = []

        def capture(*args, **kwargs):
            parsed = parser(*args, **kwargs)
            captured.append((kwargs["compute_interfaces"], parsed))
            return parsed

        monkeypatch.setattr(schema, parser_name, capture)
        target = schema.parse_boltz_schema(
            tmp_path / "input.yaml",
            {
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": "A", "msa": "empty"}}
                ],
                "templates": [{file_format: str(path), "chain_id": "A"}],
            },
            ccd={"ALA": _make_ala_mol()},
            boltz_2=True,
        )

        assert len(captured) == 1
        flag, parsed = captured[0]
        assert flag is False
        assert len(parsed.data.chains) == 2
        assert parsed.info.num_interfaces == 0
        assert parsed.data.interfaces.tolist() == []
        assert len(target.record.templates) == 1
        template = target.templates[path.stem]
        assert len(template.chains) == 2
        assert template.residues["name"].tolist() == ["ALA", "ALA"]
        assert template.interfaces.tolist() == []


class TestAffinityParsing:
    """Repeated ligand copies should remain valid affinity inputs."""

    @pytest.fixture(autouse=True)
    def _check_deps(self):
        """Skip if parser deps are missing."""
        try:
            from boltz.data.parse.schema import parse_boltz_schema  # noqa: F401
        except ImportError as e:
            pytest.skip(f"Cannot import schema: {e}")

    def test_repeated_binder_keeps_requested_chain(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ):
        """A repeated ligand binder should preserve the requested chain name."""
        from boltz.data.parse.schema import parse_boltz_schema

        ligand = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(ligand, randomSeed=42)
        for idx, atom in enumerate(ligand.GetAtoms()):
            atom.SetProp("name", f"C{idx + 1}")
            atom.SetProp("leaving_atom", "0")

        ccd = {"TST": ligand}

        def _mock_get_mol(res_name, mols, moldir):
            if res_name in mols:
                return mols[res_name]
            return _mock_residue_mol(res_name, mols, moldir)

        monkeypatch.setattr("boltz.data.parse.schema.get_mol", _mock_get_mol)

        schema = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": "AA", "msa": "empty"}},
                {"ligand": {"id": ["L1", "L2"], "ccd": "TST"}},
            ],
            "properties": [
                {"affinity": {"binder": "L1"}},
            ],
        }

        target = parse_boltz_schema(
            Path("test.yaml"),
            schema,
            ccd=ccd,
            mol_dir=tmp_path,
            boltz_2=True,
        )

        assert target.record.affinity is not None
        assert target.record.affinity.chain_name == "L1"
        ligand_chains = [
            chain for chain in target.record.chains if chain.entity_id == 1
        ]
        assert [chain.chain_name for chain in ligand_chains] == ["L1", "L2"]


class TestChainIdLength:
    """Chain ids longer than the stored field used to fail with an opaque KeyError.

    Reported upstream by @alexcritschristoph in jwohlwend/boltz#181.
    """

    @staticmethod
    def _schema(chain_id):
        return {
            "version": 1,
            "sequences": [{"ligand": {"id": chain_id, "smiles": "CCO"}}],
        }

    def test_limit_matches_the_stored_field(self):
        from boltz.data.parse.schema import MAX_CHAIN_NAME_LENGTH

        assert MAX_CHAIN_NAME_LENGTH == 5

    def test_longest_allowed_id_parses(self):
        from boltz.data.parse.schema import parse_boltz_schema

        target = parse_boltz_schema(Path("test.yaml"), self._schema("ABCDE"), ccd={}, boltz_2=True)
        assert [str(c["name"]) for c in target.structure.chains] == ["ABCDE"]

    @pytest.mark.parametrize("chain_id", ["ABCDEF", ["L1", "LIGAND"]])
    def test_too_long_id_raises_clear_error(self, chain_id):
        from boltz.data.parse.schema import parse_boltz_schema

        with pytest.raises(ValueError, match="at most 5 characters"):
            parse_boltz_schema(Path("test.yaml"), self._schema(chain_id), ccd={}, boltz_2=True)


class TestInferenceConstraintEndpoints:
    """Pocket and contact references resolve against the input chains."""

    @pytest.fixture
    def schema(self, monkeypatch):
        monkeypatch.setattr("boltz.data.parse.schema.get_mol", _mock_residue_mol)
        return {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": "AAA", "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": "CCO"}},
            ],
        }

    @staticmethod
    def _parse(schema, constraints, *, boltz_2=True):
        from boltz.data.parse.schema import parse_boltz_schema

        return parse_boltz_schema(
            Path("constraints.yaml"),
            {**schema, "constraints": constraints},
            ccd={},
            boltz_2=boltz_2,
        )

    @pytest.mark.parametrize(("boltz_2", "force"), [(False, False), (True, True)])
    def test_valid_endpoint_feature_parity(self, schema, boltz_2, force):
        """Valid pocket restraints retain their exact tuples and features."""
        import torch

        from boltz.data import const
        from boltz.data.types import Input

        constraints = [
            {
                "pocket": {
                    "binder": "B",
                    "contacts": [["A", 1], ["A", np.int64(3)]],
                    "force": force,
                }
            }
        ]
        if boltz_2:
            constraints.append(
                {"contact": {"token1": ["A", 2], "token2": ["B", "C1"], "force": True}}
            )
        target = self._parse(schema, constraints, boltz_2=boltz_2)
        data = Input(target.structure, {}, target.record)
        options = target.record.inference_options
        expected_pocket = [(1, [(0, 0), (0, 2)], 6.0, force)]
        assert options.pocket_constraints == expected_pocket

        if boltz_2:
            from boltz.data.feature.featurizerv2 import (
                process_contact_feature_constraints,
                process_token_features,
            )
            from boltz.data.tokenize.boltz2 import Boltz2Tokenizer

            ligand_start = int(target.structure.chains[1]["atom_idx"])
            expected_contacts = [((0, 1), (1, ligand_start), 6.0, True)]
            assert options.contact_constraints == expected_contacts
            tokens = Boltz2Tokenizer().tokenize(data)
            actual = process_token_features(
                tokens,
                np.random.default_rng(0),
                inference_pocket_constraints=options.pocket_constraints,
                inference_contact_constraints=options.contact_constraints,
            )
            labels = const.contact_conditioning_info
            expected = torch.full((6, 6), labels["UNSELECTED"])
            expected[3:, [0, 2]] = labels["BINDER>POCKET"]
            expected[[0, 2], 3:] = labels["POCKET>BINDER"]
            expected[1, 3] = expected[3, 1] = labels["CONTACT"]
            assert torch.equal(actual["contact_conditioning"].argmax(-1), expected)
            thresholds = (expected != labels["UNSELECTED"]).float() * 6.0
            assert torch.equal(actual["contact_threshold"], thresholds)

            guidance = process_contact_feature_constraints(
                tokens, options.pocket_constraints, options.contact_constraints
            )
            res1, res2, res3 = [
                range(res["atom_idx"], res["atom_idx"] + res["atom_num"])
                for res in target.structure.residues[:3]
            ]
            ligand_atoms = range(ligand_start, ligand_start + 3)
            expected_pairs = (
                list(product(ligand_atoms, res1))
                + list(product(ligand_atoms, res3))
                + list(product(res2, [ligand_start]))
            )
            assert guidance["contact_pair_index"].T.tolist() == [
                list(pair) for pair in expected_pairs
            ]
        else:
            from boltz.data.feature.featurizer import process_token_features
            from boltz.data.tokenize.boltz import BoltzTokenizer

            tokens = BoltzTokenizer().tokenize(data)
            binder, contacts, _, _ = options.pocket_constraints[0]
            actual = process_token_features(
                tokens, inference_binder=binder, inference_pocket=contacts
            )
            labels = const.pocket_contact_info
            expected = ("POCKET", "UNSELECTED", "POCKET", "BINDER", "BINDER", "BINDER")
            assert actual["pocket_feature"].argmax(-1).tolist() == [
                labels[name] for name in expected
            ]

    @pytest.mark.parametrize(
        ("bad_index", "boltz_2", "force"),
        [(0, True, False), (-1, True, True), (4, False, False), (9999, True, True)],
    )
    def test_bad_contact_rejects_whole_pocket(self, schema, bad_index, boltz_2, force):
        """An invalid contact rejects the input even after a valid contact."""
        pocket = {
            "binder": "B",
            "contacts": [["A", 1], ["A", bad_index]],
            "force": force,
        }
        error = rf"{bad_index} is out of range.*'A'.*1\.\.3"
        with pytest.raises(ValueError, match=error):
            self._parse(schema, [{"pocket": pocket}], boltz_2=boltz_2)

    @pytest.mark.parametrize(
        "index", [True, np.bool_(False), 1.0, 1.5, "1", np.timedelta64(1)]
    )
    def test_polymer_references_require_strict_integer(self, schema, index):
        pocket = {"binder": "B", "contacts": [["A", index]]}
        with pytest.raises(TypeError, match="for polymer chain 'A'.*1-based integer"):
            self._parse(schema, [{"pocket": pocket}])

    @pytest.mark.parametrize("endpoint", ["token1", "token2"])
    def test_contact_constraint_validates_both_endpoints(self, schema, endpoint):
        contact = {"token1": ["A", 1], "token2": ["B", "C1"], "force": True}
        contact[endpoint] = ["A", 4]
        with pytest.raises(ValueError, match=r"4 is out of range.*'A'.*1\.\.3"):
            self._parse(schema, [{"contact": contact}])

    @pytest.mark.parametrize(
        ("binder", "reference", "error"),
        [
            ("Z", ["A", 1], "Pocket binder 'Z' is not a chain"),
            (["B"], ["A", 1], r"Pocket binder \['B'\] is not a chain"),
            ("B", ["Z", 1], "Chain 'Z' not found"),
            ("A", ["B", "BAD"], "Atom 'BAD' not found in non-polymer chain 'B'"),
        ],
    )
    def test_unknown_endpoint_diagnostic(self, schema, binder, reference, error):
        pocket = {"binder": binder, "contacts": [reference]}
        with pytest.raises(ValueError, match=error):
            self._parse(schema, [{"pocket": pocket}])

    def test_yaml_preprocessing_reports_invalid_constraint(self, schema, tmp_path):
        """The native preprocessing entry point follows the configured error policy."""
        import yaml

        from boltz.main import process_input

        schema["constraints"] = [{"pocket": {"binder": "B", "contacts": [["A", 4]]}}]
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump(schema))
        kwargs = {
            "path": path,
            "ccd": {},
            "msa_dir": tmp_path,
            "mol_dir": tmp_path,
            "boltz2": True,
            "use_msa_server": False,
            "msa_server_url": "",
            "msa_pairing_strategy": "greedy",
            "msa_server_username": None,
            "msa_server_password": None,
            "api_key_header": None,
            "api_key_value": None,
            "max_msa_seqs": 1,
            "processed_msa_dir": tmp_path,
            "processed_constraints_dir": tmp_path,
            "processed_templates_dir": tmp_path,
            "processed_mols_dir": tmp_path,
            "structure_dir": tmp_path,
            "records_dir": tmp_path,
        }
        error = "Residue index 4 is out of range for chain 'A'"
        with pytest.raises(ValueError, match=error):
            process_input(**kwargs)
        result = process_input(**kwargs, skip_bad_inputs=True)
        assert result.startswith(f"bad.yaml: {error}")
        assert list(tmp_path.iterdir()) == [path]


class TestEntityChemistryGrouping:
    """Entity reuse must preserve chemistry without weakening MSA consistency."""

    @pytest.fixture(autouse=True)
    def _residue_components(self, monkeypatch):
        """Use tiny local CCD components through the production polymer parser."""
        modified = _make_named_mol(
            [("N", 7), ("CA", 6), ("C", 6), ("O", 8), ("P", 15)],
            [
                (0, 1, Chem.BondType.SINGLE),
                (1, 2, Chem.BondType.SINGLE),
                (2, 3, Chem.BondType.DOUBLE),
                (1, 4, Chem.BondType.SINGLE),
            ],
        )

        def get_mol(name, mols, mol_dir):
            if name == "MOD":
                return modified
            return _mock_residue_mol(name, mols, mol_dir)

        monkeypatch.setattr("boltz.data.parse.schema.get_mol", get_mol)

    @staticmethod
    def _parse(entries, tmp_path, boltz_2=True):
        from boltz.data.parse.schema import parse_boltz_schema

        return parse_boltz_schema(
            tmp_path / "input.yaml", {"sequences": entries}, ccd={}, boltz_2=boltz_2
        )

    @staticmethod
    def _residue_names(target, chain):
        start = int(chain["res_idx"])
        return list(target.structure.residues[start : start + chain["res_num"]]["name"])

    @pytest.mark.parametrize("polymer", ["dna", "rna"])
    def test_modified_nucleotide_counts_as_one_residue(self, tmp_path, polymer):
        from boltz.data.feature.featurizerv2 import process_token_features
        from boltz.data.parse.schema import parse_boltz_schema
        from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
        from boltz.data.types import Input

        sequence = {
            "id": ["A", "B"],
            "sequence": "AC",
            "modifications": [{"position": 2, "ccd": "MOD"}],
        }
        contacts = [["A", 2]]
        schema = {
            "sequences": [{polymer: sequence}],
            "constraints": [{"pocket": {"binder": "B", "contacts": contacts}}],
        }
        path = tmp_path / "modified.yaml"
        target = parse_boltz_schema(path, schema, ccd={}, boltz_2=True)
        options = target.record.inference_options
        assert options.pocket_constraints == [(1, [(0, 1)], 6.0, False)]
        tokens = Boltz2Tokenizer().tokenize(Input(target.structure, {}, target.record))
        features = process_token_features(
            tokens,
            np.random.default_rng(0),
            inference_pocket_constraints=options.pocket_constraints,
            inference_contact_constraints=[],
        )
        pocket_chain = tokens.tokens["asym_id"] == 0
        modified = tokens.tokens["res_idx"][pocket_chain] == 1
        conditioned = features["contact_threshold"].numpy().any(axis=1)
        assert modified.sum() == 1
        assert tokens.tokens[pocket_chain][modified]["atom_num"].item() > 1
        np.testing.assert_array_equal(conditioned[pocket_chain], modified)
        contacts[:] = [["A", 3]]
        with pytest.raises(ValueError, match=r"3 is out of range.*'A'.*1\.\.2"):
            parse_boltz_schema(path, schema, ccd={}, boltz_2=True)

    @pytest.mark.parametrize("boltz_2", [False, True])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "polymer,sequence,ordinary",
        [
            ("protein", "AS", ["ALA", "SER"]),
            ("dna", "AC", ["DA", "DC"]),
            ("rna", "AC", ["A", "C"]),
        ],
    )
    def test_different_modifications_preserve_each_chain(
        self, tmp_path, polymer, sequence, ordinary, reverse, boltz_2
    ):
        """Separate unmodified and modified polymers in either input order."""
        entries = [
            {polymer: {"id": "A", "sequence": sequence}},
            {
                polymer: {
                    "id": ["B", "C"],
                    "sequence": sequence,
                    "modifications": [{"position": 2, "ccd": "MOD"}],
                }
            },
        ]
        target = self._parse(entries[::-1] if reverse else entries, tmp_path, boltz_2)
        chains = {str(c["name"]): c for c in target.structure.chains}
        assert self._residue_names(target, chains["A"]) == ordinary
        for name in ("B", "C"):
            assert self._residue_names(target, chains[name]) == [ordinary[0], "MOD"]
            residue = target.structure.residues[int(chains[name]["res_idx"]) + 1]
            atoms = target.structure.atoms[
                int(residue["atom_idx"]) : int(
                    residue["atom_idx"] + residue["atom_num"]
                )
            ]
            assert 15 in atoms["element"]
        from boltz.data.write.mmcif import to_mmcif
        from gemmi import cif

        block = cif.read_string(to_mmcif(target.structure, boltz2=boltz_2))[0]
        entity_ids = dict(block.find(["_struct_asym.id", "_struct_asym.entity_id"]))
        assert entity_ids["A"] != entity_ids["B"] == entity_ids["C"]
        atom_rows = block.find(
            [
                "_atom_site.label_asym_id",
                "_atom_site.label_comp_id",
                "_atom_site.type_symbol",
            ]
        )
        for name in ("B", "C"):
            assert any(tuple(row) == (name, "MOD", "P") for row in atom_rows)

        assert chains["A"]["entity_id"] != chains["B"]["entity_id"]
        assert chains["B"]["entity_id"] == chains["C"]["entity_id"]
        assert [int(chains[c]["sym_id"]) for c in ("A", "B", "C")] == [0, 0, 1]
        assert target.sequences == {0: sequence, 1: sequence}
        for chain in target.record.chains:
            assert chain.entity_id == chains[chain.chain_name]["entity_id"]
            assert chain.msa_id == (0 if polymer == "protein" else -1)

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("boltz_2", [False, True])
    @pytest.mark.parametrize("polymer", ["protein", "dna", "rna"])
    def test_cyclic_settings_survive_input_order(
        self, tmp_path, reverse, boltz_2, polymer
    ):
        """Linear and cyclic copies carry distinct periods and entity identities."""
        entries = [
            {polymer: {"id": "A", "sequence": "AC"}},
            {polymer: {"id": "B", "sequence": "AC", "cyclic": True}},
        ]
        target = self._parse(entries[::-1] if reverse else entries, tmp_path, boltz_2)
        chains = {str(c["name"]): c for c in target.structure.chains}
        assert chains["A"]["cyclic_period"] == 0
        assert chains["B"]["cyclic_period"] == 2
        assert chains["A"]["entity_id"] != chains["B"]["entity_id"]

        import numpy as np
        import torch
        from gemmi import cif
        from boltz.data.write.mmcif import to_mmcif

        chain_table = target.structure.chains.copy()
        plddts = torch.linspace(0.5, 0.9, len(target.structure.residues))
        block = cif.read_string(
            to_mmcif(target.structure, plddts=plddts, boltz2=boltz_2)
        )[0]
        assert set(block.find_values("_struct_asym.id")) == {"A", "B"}
        assert len(set(block.find_values("_struct_asym.entity_id"))) == 1
        assert set(block.find_values("_atom_site.label_asym_id")) == {"A", "B"}
        assert set(block.find_values("_ma_qa_metric_local.label_asym_id")) == {"A", "B"}
        assert len(block.find_values("_ma_qa_metric_local.metric_value")) == 4
        closing_atoms = ("C", "N") if polymer == "protein" else ("O3'", "P")
        rows = block.find(
            [
                "_struct_conn.ptnr1_label_asym_id",
                "_struct_conn.ptnr1_label_seq_id",
                "_struct_conn.ptnr1_label_atom_id",
                "_struct_conn.ptnr2_label_asym_id",
                "_struct_conn.ptnr2_label_seq_id",
                "_struct_conn.ptnr2_label_atom_id",
            ]
        )
        assert [tuple(cif.as_string(value) for value in row) for row in rows] == [
            ("B", "2", closing_atoms[0], "B", "1", closing_atoms[1])
        ]
        np.testing.assert_array_equal(target.structure.chains, chain_table)

    def test_equivalent_modification_descriptions_group(self, tmp_path):
        """Reordered positions and redundant writes retain ordinary symmetry copies."""
        modifications = [
            [{"position": 1, "ccd": "MOD"}, {"position": 2, "ccd": "MOD"}],
            [{"position": 2, "ccd": "MOD"}, {"position": 1, "ccd": "MOD"}],
            [
                {"position": 1, "ccd": "ALA"},
                {"position": 1, "ccd": "MOD"},
                {"position": 2, "ccd": "MOD"},
            ],
        ]
        target = self._parse(
            [
                {"protein": {"id": name, "sequence": "AS", "modifications": mods}}
                for name, mods in zip(("A", "B", ["C", "D"]), modifications)
            ],
            tmp_path,
        )
        assert list(target.structure.chains["entity_id"]) == [0, 0, 0, 0]
        assert list(target.structure.chains["sym_id"]) == [0, 1, 2, 3]
        for chain in target.structure.chains:
            assert self._residue_names(target, chain) == ["MOD", "MOD"]

    def test_modification_position_and_last_write_matter(self, tmp_path):
        """Position and the final write determine the resulting residue chemistry."""
        modifications = [
            [{"position": 1, "ccd": "MOD"}],
            [{"position": 2, "ccd": "MOD"}],
            [{"position": 1, "ccd": "MOD"}, {"position": 1, "ccd": "ALA"}],
        ]
        target = self._parse(
            [
                {"protein": {"id": name, "sequence": "AS", "modifications": mods}}
                for name, mods in zip(("A", "B", "C"), modifications)
            ],
            tmp_path,
        )
        assert list(target.structure.chains["entity_id"]) == [0, 1, 2]
        assert [self._residue_names(target, c) for c in target.structure.chains] == [
            ["MOD", "SER"],
            ["ALA", "MOD"],
            ["ALA", "SER"],
        ]

    def test_ordinary_grouping_and_defaults(self, tmp_path):
        """Absent and explicit defaults group, while different sequences stay apart."""
        target = self._parse(
            [
                {"protein": {"id": "A", "sequence": "AS"}},
                {
                    "protein": {
                        "id": ["B", "C"],
                        "sequence": "AS",
                        "modifications": [],
                        "cyclic": False,
                        "msa": None,
                    }
                },
                {"protein": {"id": "D", "sequence": "AA", "msa": ""}},
                {"ligand": {"id": "L1", "ccd": "ALA"}},
                {"ligand": {"id": "L2", "ccd": "ALA"}},
            ],
            tmp_path,
        )
        assert list(target.structure.chains["name"]) == ["A", "B", "C", "D", "L1", "L2"]
        assert list(target.structure.chains["entity_id"]) == [0, 0, 0, 1, 2, 2]
        assert list(target.structure.chains["sym_id"]) == [0, 1, 2, 0, 0, 1]
        assert target.sequences == {0: "AS", 1: "AA"}

    @pytest.mark.parametrize(
        "chemistry",
        [
            {},
            {"cyclic": True},
            {
                "modifications": [{"position": 2, "ccd": "MOD"}],
            },
        ],
    )
    @pytest.mark.parametrize("msas", [("a.a3m", "b.a3m"), ("empty", 0)])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_msa_consistency_remains_sequence_wide(
        self, tmp_path, chemistry, msas, reverse
    ):
        """Splitting chemistry groups must not allow conflicting sequence MSAs."""
        entries = [
            {"protein": {"id": "A", "sequence": "AS", "msa": msas[0]}},
            {"protein": {"id": "B", "sequence": "AS", "msa": msas[1], **chemistry}},
        ]
        with pytest.raises(ValueError, match="same sequence must share the same MSA"):
            self._parse(entries[::-1] if reverse else entries, tmp_path)

    def test_equivalent_msa_paths_across_chemistry_groups(self, tmp_path):
        """MSA path normalization and sharing remain independent of entity chemistry."""
        target = self._parse(
            [
                {"protein": {"id": "A", "sequence": "AS", "msa": "custom.a3m"}},
                {
                    "protein": {
                        "id": "B",
                        "sequence": "AS",
                        "msa": "sub/../custom.a3m",
                        "cyclic": True,
                    }
                },
            ],
            tmp_path,
        )
        assert [c.msa_id for c in target.record.chains] == [
            str(tmp_path / "custom.a3m")
        ] * 2
        assert list(target.structure.chains["entity_id"]) == [0, 1]

    def test_custom_and_auto_msa_mixing_still_rejected(self, tmp_path):
        """Different sequences must still obey the input-wide MSA mode rule."""
        with pytest.raises(
            ValueError, match="Cannot mix custom and auto-generated MSAs"
        ):
            self._parse(
                [
                    {"protein": {"id": "A", "sequence": "AS", "msa": "custom.a3m"}},
                    {"protein": {"id": "B", "sequence": "AA"}},
                ],
                tmp_path,
            )

    @pytest.mark.parametrize("boltz_2", [False, True])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "polymer,sequence,code,ordinary",
        [
            ("protein", "AS", "ALA", ["ALA", "SER"]),
            ("protein", "MS", "MSE", ["MET", "SER"]),
            ("dna", "AC", "DA", ["DA", "DC"]),
            ("rna", "AC", "A", ["A", "C"]),
        ],
    )
    def test_no_op_modifications_preserve_entity_and_symmetry(
        self, tmp_path, boltz_2, reverse, polymer, sequence, code, ordinary
    ):
        """Native codes, normalized aliases and overwritten writes match plain copies."""
        entries = [
            {polymer: {"id": "A", "sequence": sequence}},
            {
                polymer: {
                    "id": "B",
                    "sequence": sequence,
                    "modifications": [{"position": 1, "ccd": code}],
                }
            },
            {
                polymer: {
                    "id": "C",
                    "sequence": sequence,
                    "modifications": [
                        {"position": 1, "ccd": "MOD"},
                        {"position": 1, "ccd": code},
                    ],
                }
            },
        ]
        target = self._parse(entries[::-1] if reverse else entries, tmp_path, boltz_2)
        assert list(target.structure.chains["entity_id"]) == [0, 0, 0]
        assert list(target.structure.chains["sym_id"]) == [0, 1, 2]
        for chain in target.structure.chains:
            assert self._residue_names(target, chain) == ordinary
        assert target.sequences == {0: sequence}

    @pytest.mark.parametrize("boltz_2", [False, True])
    def test_same_residues_with_different_raw_sequences_remain_separate(
        self, tmp_path, boltz_2
    ):
        """MSA and alignment identity must retain the original input sequence."""
        target = self._parse(
            [
                {
                    "protein": {
                        "id": "A",
                        "sequence": "AS",
                        "modifications": [{"position": 1, "ccd": "MSE"}],
                    }
                },
                {"protein": {"id": "B", "sequence": "MS"}},
            ],
            tmp_path,
            boltz_2,
        )
        assert list(target.structure.chains["entity_id"]) == [0, 1]
        assert target.sequences == {0: "AS", 1: "MS"}
        for chain in target.structure.chains:
            assert self._residue_names(target, chain) == ["MET", "SER"]

        from gemmi import cif
        from boltz.data.write.mmcif import to_mmcif

        block = cif.read_string(to_mmcif(target.structure, boltz2=boltz_2))[0]
        assert set(block.find_values("_struct_asym.id")) == {"A", "B"}
        assert len(set(block.find_values("_struct_asym.entity_id"))) == 1

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "modifications", [None, [{"ccd": "SEP"}], [{"position": 1, "ccd": "SEP"}]]
    )
    def test_ignored_ligand_modifications_preserve_affinity_copies(
        self, tmp_path, reverse, modifications
    ):
        """Ignored ligand fields must not split chemically identical binder copies."""
        from boltz.data.parse.schema import parse_boltz_schema
        from boltz.data.types import Manifest
        from boltz.main import expand_affinity_records

        entries = [
            {"ligand": {"id": "L1", "smiles": "CCO"}},
            {"ligand": {"id": "L2", "smiles": "CCO", "modifications": modifications}},
        ]
        target = parse_boltz_schema(
            tmp_path / "input.yaml",
            {
                "sequences": entries[::-1] if reverse else entries,
                "properties": [{"affinity": {"binder": "L1"}}],
            },
            ccd={},
            boltz_2=True,
        )
        assert list(target.structure.chains["entity_id"]) == [0, 0]
        assert list(target.structure.chains["sym_id"]) == [0, 1]
        expanded = expand_affinity_records(Manifest([target.record]))
        assert {r.affinity.chain_name for r in expanded.records} == {"L1", "L2"}
        assert len(expanded.records) == 2

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("representation", [{"ccd": "ALA"}, {"smiles": "CCO"}])
    def test_cyclic_ligand_rejected_in_either_order(
        self, tmp_path, reverse, representation
    ):
        """An invalid later ligand cannot hide behind an ordinary grouped copy."""
        entries = [
            {"ligand": {"id": "L1", **representation}},
            {"ligand": {"id": "L2", **representation, "cyclic": True}},
        ]
        with pytest.raises(
            AssertionError, match="Cyclic flag is not supported for ligands"
        ):
            self._parse(entries[::-1] if reverse else entries, tmp_path)

    def test_direct_polymer_parsing_retains_mse_normalization(self, tmp_path):
        """Direct callers use the same residue normalization as entity grouping."""
        from boltz.data import const
        from boltz.data.parse.schema import parse_polymer

        chain = parse_polymer(
            sequence=["MSE", "SER"],
            raw_sequence="MS",
            entity=0,
            chain_type=const.chain_type_ids["PROTEIN"],
            components={},
            cyclic=False,
            mol_dir=tmp_path,
        )
        assert [res.name for res in chain.residues] == ["MET", "SER"]

    @pytest.mark.parametrize("sequence_a,sequence_b", [("XA", "BA"), ("X", "B")])
    def test_unknown_residues_serialize_with_valid_chain_references(
        self, tmp_path, sequence_a, sequence_b
    ):
        """Honor the output library's special identity rules for unknown entities."""
        from gemmi import cif
        from boltz.data.write.mmcif import to_mmcif

        target = self._parse(
            [
                {"protein": {"id": "A", "sequence": sequence_a}},
                {"protein": {"id": "B", "sequence": sequence_b}},
            ],
            tmp_path,
        )
        block = cif.read_string(to_mmcif(target.structure, boltz2=True))[0]
        assert list(target.structure.chains["entity_id"]) == [0, 1]
        assert set(block.find_values("_struct_asym.id")) == {"A", "B"}
        assert set(block.find_values("_struct_asym.entity_id")) <= set(
            block.find_values("_entity.id")
        )

    def test_single_residue_linear_and_cyclic_copies_serialize(self, tmp_path):
        """Output entity equivalence also applies when no closure bond is defined."""
        from gemmi import cif
        from boltz.data.write.mmcif import to_mmcif

        target = self._parse(
            [
                {"protein": {"id": "A", "sequence": "A"}},
                {"protein": {"id": "B", "sequence": "A", "cyclic": True}},
            ],
            tmp_path,
        )
        block = cif.read_string(to_mmcif(target.structure, boltz2=True))[0]
        assert list(target.structure.chains["entity_id"]) == [0, 1]
        assert set(block.find_values("_struct_asym.id")) == {"A", "B"}
        assert len(set(block.find_values("_struct_asym.entity_id"))) == 1
        assert not block.find_values("_struct_conn.id")

    def test_equivalent_ccd_forms_serialize_without_changing_internal_ids(
        self, tmp_path
    ):
        """A string and singleton CCD list can share an output entity."""
        from gemmi import cif
        from boltz.data.write.mmcif import to_mmcif

        target = self._parse(
            [
                {"ligand": {"id": "A", "ccd": "ALA"}},
                {"ligand": {"id": "B", "ccd": ["ALA"]}},
            ],
            tmp_path,
        )
        block = cif.read_string(to_mmcif(target.structure, boltz2=True))[0]
        assert list(target.structure.chains["entity_id"]) == [0, 1]
        assert set(block.find_values("_struct_asym.id")) == {"A", "B"}
        assert len(set(block.find_values("_struct_asym.entity_id"))) == 1
