"""Chiral constraints scored against deposited experimental coordinates.

The orientation correction in #59 was established on RDKit-embedded and CCD ideal
geometry. These tests check it against two deposited X-ray ligand copies instead,
which is the evidence the merged change did not yet carry.

A deposited copy is taken as correctly built, so an inverted verdict on one is wrong
unless that copy really is the mirror of its CCD reference. Both cases below come
from the wwPDB (CC0) and are inlined here, so the tests need no RCSB download and no
components file:

- BSO (biotin D-sulfoxide) in 3WYP at 1.30 A, chain B. The sulfoxide S1 is built as
  its CCD definition specifies, so it must not be flagged. Its three carbon centres
  are controls in the same ligand. Before the correction, S1 was flagged and the
  carbons were not.
- OO0 in 9KAU at 1.95 A. This deposited copy is the mirror of the CCD reference at
  SG: the legacy and CIP labels both flip, so flagging it is correct. Before the
  correction this true inversion was missed.

Each reference molecule is rebuilt from its CCD definition's ideal coordinates and
stored as a molblock plus the CCD atom names, which reproduces the constraints the
components file gives for these ligands.
"""

from pathlib import Path

import pytest

# Reference molecules: CCD ideal coordinates, with the CCD atom names alongside.
_BSO_NAMES = [
    "C11", "O11", "O12", "C10", "C9", "C8", "C7", "C2", "S1",
    "C6", "C5", "N1", "C3", "O3", "N2", "C4", "O10",
]

_BSO_MOLBLOCK = """
     RDKit          3D

 17 18  0  0  0  0  0  0  0  0999 V2000
    5.1570    0.3630   -0.1770 C   0  0  0  0  0  0  0  0  0  0  0  0
    6.3650   -0.1890   -0.3700 O   0  0  0  0  0  0  0  0  0  0  0  0
    5.0300    1.5640   -0.2080 O   0  0  0  0  0  0  0  0  0  0  0  0
    3.9590   -0.5150    0.0780 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.7160    0.3580    0.2630 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000   -0.5330    0.5220 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.2580    0.3400    0.7070 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.9590   -0.5510    0.9650 C   0  0  2  0  0  0  0  0  0  0  0  0
   -1.4240   -1.4940   -0.5510 S   0  0  0  0  0  0  0  0  0  0  0  0
   -3.2250   -1.5950   -0.2260 C   0  0  0  0  0  0  0  0  0  0  0  0
   -3.4830   -0.2800    0.5410 C   0  0  2  0  0  0  0  0  0  0  0  0
   -3.9050    0.7510   -0.4080 N   0  0  0  0  0  0  0  0  0  0  0  0
   -3.0470    1.7780   -0.3430 C   0  0  0  0  0  0  0  0  0  0  0  0
   -3.1540    2.7760   -1.0280 O   0  0  0  0  0  0  0  0  0  0  0  0
   -2.0600    1.6040    0.5470 N   0  0  0  0  0  0  0  0  0  0  0  0
   -2.2270    0.2970    1.2000 C   0  0  2  0  0  0  0  0  0  0  0  0
   -0.8590   -2.7960   -0.4990 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  2  0
  1  4  1  0
  4  5  1  0
  5  6  1  0
  6  7  1  0
  8  7  1  6
  8  9  1  0
  8 16  1  0
  9 10  1  1
  9 17  2  0
 11 10  1  6
 11 12  1  0
 11 16  1  0
 12 13  1  0
 13 14  2  0
 13 15  1  0
 16 15  1  6
M  END
"""

_OO0_NAMES = ["N", "CA", "CB", "SG", "O1", "C3", "C4", "C5", "C", "OXT", "O"]

_OO0_MOLBLOCK = """
     RDKit          3D

 11 10  0  0  0  0  0  0  0  0999 V2000
    1.5110    1.5560    0.8070 N   0  0  0  0  0  0  0  0  0  0  0  0
    1.6090    0.1350    0.4480 C   0  0  1  0  0  0  0  0  0  0  0  0
    0.4430   -0.2400   -0.4690 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.1250    0.0590    0.3930 S   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2120   -0.7940    1.5260 O   0  0  0  0  0  0  0  0  0  0  0  0
   -2.3660   -0.4370   -0.8340 C   0  0  0  0  0  0  0  0  0  0  0  0
   -3.7460   -0.2450   -0.2590 C   0  0  0  0  0  0  0  0  0  0  0  0
   -4.5580    0.6380   -0.7850 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.9110   -0.1130   -0.2690 C   0  0  0  0  0  0  0  0  0  0  0  0
    3.4110   -1.3570   -0.3400 O   0  0  0  0  0  0  0  0  0  0  0  0
    3.5050    0.8070   -0.7790 O   0  0  0  0  0  0  0  0  0  0  0  0
  2  1  1  6
  2  3  1  0
  4  3  1  6
  4  5  2  0
  4  6  1  0
  6  7  1  0
  7  8  2  0
  2  9  1  0
  9 10  1  0
  9 11  2  0
M  END
"""

_CIF_HEADER = """loop_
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
"""


def _cif(entry: str, code: str, atom_lines: str) -> str:
    """Wrap deposited ligand coordinates as a single non-polymer entity."""
    return (
        f"data_{entry}_{code}\n"
        f"_entry.id {entry}_{code}\n"
        "loop_\n_entity.id\n_entity.type\n1 non-polymer\n"
        "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\n"
        + _CIF_HEADER
        + atom_lines
    )


# Deposited coordinates, wwPDB entries 3WYP (chain B) and 9KAU, heavy atoms only.
_BSO_3WYP_CIF = _cif(
    "3WYP",
    "BSO",
    """HETATM 1 C C11 . BSO A 1 . ? 19.877 -16.908 15.756 1.00 7.15 1 BSO A C11 1
HETATM 2 O O11 . BSO A 1 . ? 20.337 -18.051 15.297 1.00 7.68 1 BSO A O11 1
HETATM 3 O O12 . BSO A 1 . ? 19.310 -16.140 14.888 1.00 8.48 1 BSO A O12 1
HETATM 4 C C10 . BSO A 1 . ? 20.078 -16.496 17.189 1.00 7.41 1 BSO A C10 1
HETATM 5 C C9 . BSO A 1 . ? 20.105 -17.693 18.146 1.00 6.75 1 BSO A C9 1
HETATM 6 C C8 . BSO A 1 . ? 18.678 -18.310 18.235 1.00 6.53 1 BSO A C8 1
HETATM 7 C C7 . BSO A 1 . ? 18.776 -19.438 19.284 1.00 6.51 1 BSO A C7 1
HETATM 8 C C2 . BSO A 1 . ? 17.354 -20.089 19.448 1.00 5.75 1 BSO A C2 1
HETATM 9 S S1 . BSO A 1 . ? 16.129 -19.103 20.274 1.00 6.81 1 BSO A S1 1
HETATM 10 C C6 . BSO A 1 . ? 15.021 -20.446 20.401 1.00 6.51 1 BSO A C6 1
HETATM 11 C C5 . BSO A 1 . ? 15.863 -21.668 20.682 1.00 5.88 1 BSO A C5 1
HETATM 12 N N1 . BSO A 1 . ? 16.058 -21.807 22.151 1.00 7.07 1 BSO A N1 1
HETATM 13 C C3 . BSO A 1 . ? 17.338 -21.601 22.504 1.00 5.88 1 BSO A C3 1
HETATM 14 O O3 . BSO A 1 . ? 17.780 -21.643 23.691 1.00 6.15 1 BSO A O3 1
HETATM 15 N N2 . BSO A 1 . ? 18.102 -21.405 21.436 1.00 6.53 1 BSO A N2 1
HETATM 16 C C4 . BSO A 1 . ? 17.325 -21.426 20.199 1.00 6.03 1 BSO A C4 1
HETATM 17 O O10 . BSO A 1 . ? 15.605 -18.408 19.108 1.00 16.62 1 BSO A O10 1
""",
)

_OO0_9KAU_CIF = _cif(
    "9KAU",
    "OO0",
    """HETATM 1 N N . OO0 A 1 . ? 9.102 15.355 67.353 1.00 46.11 1 OO0 A N 1
HETATM 2 C CA . OO0 A 1 . ? 7.890 16.159 67.277 1.00 41.62 1 OO0 A CA 1
HETATM 3 C CB . OO0 A 1 . ? 6.686 15.369 67.820 1.00 35.95 1 OO0 A CB 1
HETATM 4 S SG . OO0 A 1 . ? 5.496 16.555 68.530 1.00 48.62 1 OO0 A SG 1
HETATM 5 O O1 . OO0 A 1 . ? 5.069 17.697 67.395 1.00 55.33 1 OO0 A O1 1
HETATM 6 C C3 . OO0 A 1 . ? 3.981 15.738 69.116 1.00 20.98 1 OO0 A C3 1
HETATM 7 C C4 . OO0 A 1 . ? 2.927 16.132 68.088 1.00 22.48 1 OO0 A C4 1
HETATM 8 C C5 . OO0 A 1 . ? 1.840 16.788 68.434 1.00 26.53 1 OO0 A C5 1
HETATM 9 C C . OO0 A 1 . ? 8.071 17.502 68.007 1.00 31.86 1 OO0 A C 1
HETATM 10 O OXT . OO0 A 1 . ? 7.145 18.341 67.977 1.00 40.13 1 OO0 A OXT 1
HETATM 11 O O . OO0 A 1 . ? 9.127 17.810 68.613 1.00 30.68 1 OO0 A O 1
""",
)


def _reference_mol(molblock: str, names: list[str]):
    """Reference molecule with CCD atom names, as the components file supplies it."""
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(molblock, removeHs=False, sanitize=True)
    assert mol is not None, "reference molblock did not parse"
    assert mol.GetNumAtoms() == len(names)
    for atom, name in zip(mol.GetAtoms(), names, strict=True):
        atom.SetProp("name", name)
        atom.SetProp("leaving_atom", "0")
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def _score_deposited(tmp_path: Path, cif_text: str, code: str, mol):
    """Verdict per reference stereocentre, from the repo's own parser and check."""
    import numpy as np
    import torch

    from boltz.data.parse.mmcif_with_constraints import parse_mmcif
    from boltz.model.layers.structure_checks import check_structures

    path = tmp_path / f"{code}.cif"
    path.write_text(cif_text)
    parsed = parse_mmcif(str(path), mols={code: mol}, use_assembly=False)

    atoms = parsed.data.atoms
    coords = torch.tensor(np.array([a["coords"] for a in atoms]), dtype=torch.float)
    constraints = parsed.residue_constraints.chiral_atom_constraints
    reference = [c for c in constraints if c["is_reference"]]
    assert reference, "no reference chiral constraints were generated"

    index = torch.tensor(
        np.array([c["atom_idxs"] for c in reference]), dtype=torch.long
    ).T
    feats = {
        "chiral_atom_index": index[None],
        "chiral_reference_mask": torch.ones(len(reference), dtype=torch.bool)[None],
        "chiral_atom_orientations": torch.tensor(
            [bool(c["is_r"]) for c in reference]
        )[None],
    }
    checks = check_structures(coords[None], feats, multiplicity=1)
    counts = {key: int(value[0]) for key, value in checks.items()}

    # Which centre each verdict belongs to: the centre is the constraint's last atom.
    from boltz.model.layers.structure_checks import dihedral

    phi = dihedral(coords, index)
    wanted = torch.where(feats["chiral_atom_orientations"][0], phi, -phi)
    inverted = {
        str(atoms[int(index[3][i])]["name"])
        for i in range(len(reference))
        if wanted[i] < 0
    }
    return counts, inverted


class TestChiralConstraintsOnDepositedCoords:
    """Reference constraints must agree with correctly built deposited ligands."""

    @pytest.fixture(autouse=True)
    def _check_deps(self):
        """Skip when the parser or RDKit dependencies are unavailable."""
        try:
            import gemmi  # noqa: F401
            from rdkit import Chem  # noqa: F401

            from boltz.data.parse.mmcif_with_constraints import (  # noqa: F401
                parse_mmcif,
            )
            from boltz.model.layers.structure_checks import (  # noqa: F401
                check_structures,
            )
        except ImportError as e:
            pytest.skip(f"Cannot import parser deps: {e}")

    def test_sulfoxide_and_carbon_centres_are_not_flagged(self, tmp_path):
        """3WYP BSO: the sulfoxide and its three carbon centres all pass.

        Before the #59 correction the sulfoxide S1 was flagged here, so this is the
        case the old orientation got wrong on a deposited structure.
        """
        mol = _reference_mol(_BSO_MOLBLOCK, _BSO_NAMES)
        counts, inverted = _score_deposited(tmp_path, _BSO_3WYP_CIF, "BSO", mol)

        assert counts["chiral_centers_checked"] == 4
        assert inverted == set()
        assert counts["chiral_centers_inverted"] == 0
        assert counts["chiral_centers_flattened"] == 0

    def test_mirrored_copy_is_still_flagged(self, tmp_path):
        """9KAU OO0: the deposited copy is the mirror at SG, so SG must be flagged.

        Its carbon centre is a control and must not be. Before the correction this
        inversion was missed, so the test also guards the opposite error.
        """
        mol = _reference_mol(_OO0_MOLBLOCK, _OO0_NAMES)
        counts, inverted = _score_deposited(tmp_path, _OO0_9KAU_CIF, "OO0", mol)

        assert counts["chiral_centers_checked"] == 2
        assert inverted == {"SG"}
        assert counts["chiral_centers_inverted"] == 1
        assert counts["chiral_centers_flattened"] == 0
