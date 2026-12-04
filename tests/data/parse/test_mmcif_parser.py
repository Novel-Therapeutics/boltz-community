"""Tests for boltz.data.parse.mmcif and mmcif_with_constraints — CIF parsing."""

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem


# Tiny dimer inputs adapted from jwohlwend/boltz#738 (80b5150490fd).
_DIMER_CIF = """data_TEST
_entry.id TEST
loop_
_entity.id
_entity.type
1 polymer
2 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_strand_id
1 polypeptide(L) A
2 polypeptide(L) B
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
2 1 ALA
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 2
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N  N  . ALA A 1 1 ? 0.000 0.000 0.000 1.00 20.00 1 ALA A N  1
ATOM 2 C  CA . ALA A 1 1 ? 1.458 0.000 0.000 1.00 20.00 1 ALA A CA 1
ATOM 3 C  C  . ALA A 1 1 ? 2.009 1.420 0.000 1.00 20.00 1 ALA A C  1
ATOM 4 O  O  . ALA A 1 1 ? 1.251 2.390 0.000 1.00 20.00 1 ALA A O  1
ATOM 5 C  CB . ALA A 1 1 ? 1.986 -0.770 -1.210 1.00 20.00 1 ALA A CB 1
ATOM 6 N  N  . ALA B 2 1 ? 3.500 0.000 0.000 1.00 20.00 1 ALA B N  1
ATOM 7 C  CA . ALA B 2 1 ? 4.958 0.000 0.000 1.00 20.00 1 ALA B CA 1
ATOM 8 C  C  . ALA B 2 1 ? 5.509 1.420 0.000 1.00 20.00 1 ALA B C  1
ATOM 9 O  O  . ALA B 2 1 ? 4.751 2.390 0.000 1.00 20.00 1 ALA B O  1
ATOM 10 C CB . ALA B 2 1 ? 5.486 -0.770 -1.210 1.00 20.00 1 ALA B CB 1
"""

_DIMER_PDB = """\
SEQRES   1 A    1  ALA
SEQRES   1 B    1  ALA
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O
ATOM      5  CB  ALA A   1       1.986  -0.770  -1.210  1.00 20.00           C
TER
ATOM      6  N   ALA B   1       3.500   0.000   0.000  1.00 20.00           N
ATOM      7  CA  ALA B   1       4.958   0.000   0.000  1.00 20.00           C
ATOM      8  C   ALA B   1       5.509   1.420   0.000  1.00 20.00           C
ATOM      9  O   ALA B   1       4.751   2.390   0.000  1.00 20.00           O
ATOM     10  CB  ALA B   1       5.486  -0.770  -1.210  1.00 20.00           C
TER
END
"""


def _write_dimer_files(tmp_path):
    """Write small real-coordinate inputs shared by parser and bootstrap tests."""
    paths = {"cif": tmp_path / "dimer.cif", "pdb": tmp_path / "dimer.pdb"}
    paths["cif"].write_text(_DIMER_CIF)
    paths["pdb"].write_text(_DIMER_PDB)
    return paths


def _make_ala_mol():
    """Supply named residue atoms without a CCD download or conformer sampling."""
    mol = Chem.MolFromSmiles("CC(N)C(=O)O")
    for atom, name in zip(mol.GetAtoms(), ["CB", "CA", "N", "C", "O", "OXT"]):
        atom.SetProp("name", name)
        atom.SetProp("leaving_atom", "1" if name == "OXT" else "0")
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for idx in range(mol.GetNumAtoms()):
        conformer.SetAtomPosition(idx, (float(idx), 0.0, 0.0))
    mol.AddConformer(conformer)
    return mol


class TestInterfaceParsing:
    """Interface computation preserves the public parser flags and helper."""

    @pytest.mark.parametrize("file_format", ["cif", "pdb"])
    @pytest.mark.parametrize("options", [{}, {"compute_interfaces": True}])
    def test_default_and_explicit_interfaces(self, tmp_path, file_format, options):
        """Enabled parsing returns the contact without changing other parsed data."""
        from boltz.data.parse.mmcif import parse_mmcif
        from boltz.data.parse.pdb import parse_pdb
        from boltz.data.types import Interface

        path = _write_dimer_files(tmp_path)[file_format]
        parse = parse_mmcif if file_format == "cif" else parse_pdb
        kwargs = {"mols": {"ALA": _make_ala_mol()}, "use_assembly": False}
        parsed = parse(str(path), **kwargs, **options)
        disabled = parse(str(path), **kwargs, compute_interfaces=False)

        assert len(parsed.data.chains) == len(disabled.data.chains) == 2
        assert (
            parsed.data.interfaces.dtype
            == disabled.data.interfaces.dtype
            == np.dtype(Interface)
        )
        assert parsed.data.interfaces.tolist() == [(0, 1)]
        assert parsed.info.num_interfaces == 1
        assert disabled.data.interfaces.tolist() == []
        assert disabled.info.num_interfaces == 0
        for field in ("atoms", "residues", "chains"):
            np.testing.assert_array_equal(
                getattr(parsed.data, field), getattr(disabled.data, field)
            )
        assert parsed.sequences == disabled.sequences

    @pytest.mark.parametrize("separation, expected", [(0.0, [(0, 1)]), (100.0, [])])
    def test_public_helper_contacts(self, tmp_path, separation, expected):
        """The public helper computes contacts and excludes separated chains."""
        from boltz.data.parse.mmcif import compute_interfaces, parse_mmcif
        from boltz.data.types import Interface

        parsed = parse_mmcif(
            str(_write_dimer_files(tmp_path)["cif"]),
            mols={"ALA": _make_ala_mol()},
            use_assembly=False,
            compute_interfaces=False,
        )
        atoms = parsed.data.atoms.copy()
        second_chain = parsed.data.chains[1]
        start = int(second_chain["atom_idx"])
        stop = start + int(second_chain["atom_num"])
        atoms["coords"][start:stop] += separation
        interfaces = compute_interfaces(atoms, parsed.data.chains)
        assert interfaces.dtype == np.dtype(Interface)
        assert interfaces.tolist() == expected


class TestEmptyCifParsing:
    """Both mmCIF parsers must reject CIF files that contain no coordinate models."""

    @pytest.fixture(autouse=True)
    def _check_deps(self):
        """Skip if gemmi or parser deps are missing."""
        try:
            import gemmi  # noqa: F401
            from boltz.data.parse.mmcif import parse_mmcif  # noqa: F401
        except ImportError as e:
            pytest.skip(f"Cannot import parser deps: {e}")

    def _empty_cif(self, tmp_path, name="empty.cif"):
        """Write a minimal CIF with no coordinate models."""
        cif_content = """\
data_EMPTY
_entry.id EMPTY
_entity.id 1
_entity.type polymer
_entity.pdbx_description 'Empty test'
"""
        cif_path = tmp_path / name
        cif_path.write_text(cif_content)
        return cif_path

    def test_parse_mmcif_raises_valueerror(self, tmp_path):
        """CIF with no coordinate models raises ValueError, not IndexError."""
        from boltz.data.parse.mmcif import parse_mmcif

        cif_path = self._empty_cif(tmp_path)

        with pytest.raises(ValueError, match="no models"):
            parse_mmcif(str(cif_path))

    def test_parse_mmcif_with_constraints_raises_valueerror(self, tmp_path):
        """mmcif_with_constraints parser also guards against empty CIF."""
        try:
            from boltz.data.parse.mmcif_with_constraints import parse_mmcif as parse_mmcif_wc
        except ImportError as e:
            pytest.skip(f"Cannot import mmcif_with_constraints: {e}")

        cif_path = self._empty_cif(tmp_path, name="empty_wc.cif")

        with pytest.raises(ValueError, match="no models"):
            parse_mmcif_wc(str(cif_path))


class TestPdbTemplateParsing:
    """PDB template parsing should tolerate missing entity sequences."""

    @pytest.fixture(autouse=True)
    def _check_deps(self):
        """Skip if parser deps are missing."""
        try:
            import gemmi  # noqa: F401
            from boltz.data.parse.pdb import parse_pdb  # noqa: F401
        except ImportError as e:
            pytest.skip(f"Cannot import parser deps: {e}")

    @staticmethod
    def _write_atom_only_pdb(tmp_path: Path, name: str = "template.pdb") -> Path:
        """Write a minimal atom-only PDB with no SEQRES metadata."""
        pdb_content = """\
ATOM      1  N   ALA A   1      11.104  13.207  14.101  1.00 20.00           N
ATOM      2  CA  ALA A   1      12.560  13.207  14.101  1.00 20.00           C
ATOM      3  C   ALA A   1      13.000  14.500  14.800  1.00 20.00           C
ATOM      4  O   ALA A   1      12.300  15.500  14.700  1.00 20.00           O
ATOM      5  CB  ALA A   1      13.100  12.000  14.900  1.00 20.00           C
TER
END
"""
        pdb_path = tmp_path / name
        pdb_path.write_text(pdb_content)
        return pdb_path

    @staticmethod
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

    def test_parse_pdb_falls_back_to_polymer_residues(self, tmp_path, monkeypatch):
        """Atom-only template PDBs should parse instead of indexing past sequence."""
        from boltz.data.parse.pdb import parse_pdb

        pdb_path = self._write_atom_only_pdb(tmp_path)
        monkeypatch.setattr(
            "boltz.data.parse.mmcif.get_mol",
            self._mock_residue_mol,
        )

        parsed = parse_pdb(
            str(pdb_path),
            mols={},
            moldir=str(tmp_path),
            use_assembly=False,
            compute_interfaces=False,
        )

        assert parsed.sequences == {"A1": "A"}
        assert len(parsed.data.chains) == 1
        assert len(parsed.data.residues) == 1
