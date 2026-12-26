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


def _atom_cif(rows, *, include_label=True, include_alt=False, extra_tags=()):
    """Build small PyMOL-style coordinate loops with no entity category."""
    tags = [
        "group_PDB",
        "type_symbol",
        "label_atom_id",
        "label_comp_id",
        "auth_asym_id",
    ]
    if include_label:
        tags.append("label_asym_id")
    tags.append("label_seq_id")
    if include_alt:
        tags.append("label_alt_id")
    tags += ["Cartn_x", "Cartn_y", "Cartn_z", *extra_tags]
    return (
        "data_coordinates\n_refine.ls_d_res_high 2.25\nloop_\n"
        + "\n".join(f"_atom_site.{tag}" for tag in tags)
        + "\n"
        + "\n".join(rows)
        + "\n"
    )


@pytest.fixture(params=["mmcif", "mmcif_with_constraints"])
def cif_parser(request):
    if request.param == "mmcif":
        from boltz.data.parse.mmcif import parse_mmcif
    else:
        from boltz.data.parse.mmcif_with_constraints import parse_mmcif
    return parse_mmcif


@pytest.mark.parametrize(
    "contents",
    [
        "",
        "# comment only\n",
        "data_header\n_entry.id HEADER\n",
        _atom_cif(["HETATM O O HOH A A . 1 2 3"]),
        _atom_cif(["ATOM H H ALA A A 1 1 2 3"]),
    ],
    ids=["empty", "comment", "header", "water", "hydrogen"],
)
def test_empty_coordinate_cif_has_source_path(tmp_path, cif_parser, contents):
    path = tmp_path / "empty.cif"
    path.write_text(contents)
    with pytest.raises(ValueError, match="contains no models") as error:
        cif_parser(str(path))
    assert str(path) in str(error.value)


@pytest.mark.parametrize("include_label", [True, False])
def test_coordinate_block_and_missing_columns(tmp_path, cif_parser, include_label):
    path = tmp_path / "pymol.cif"
    label = " Label " if include_label else " "
    rows = [
        f"ATOM {element} {atom} ALA Auth{label}7 {x} 2 3"
        for atom, element, x in [("N", "N", 1), ("CA", "C", 2), ("C", "C", 3)]
    ]
    path.write_text(
        "data_header\n_refine.ls_d_res_high 99\n"
        "data_empty\nloop_\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        + _atom_cif(rows, include_label=include_label)
        + _DIMER_CIF
    )

    with pytest.warns(UserWarning, match="observed residues"):
        parsed = cif_parser(str(path), mols={"ALA": _make_ala_mol()})

    name = "Label" if include_label else "Auth"
    assert parsed.info.resolution == 2.25
    assert parsed.sequences == {name: "A"}
    assert parsed.data.chains["name"].tolist() == [name]
    assert len(parsed.data.ensemble) == 1
    assert parsed.data.residues["is_present"].tolist() == [True]
    np.testing.assert_allclose(
        parsed.data.atoms["coords"][parsed.data.atoms["is_present"]],
        [[1, 2, 3], [2, 2, 3], [3, 2, 3]],
    )


def _make_ion_mol():
    """Offline one-atom ligand with a fixed reference coordinate."""
    mol = Chem.MolFromSmiles("[Zn+2]")
    mol.GetAtomWithIdx(0).SetProp("name", "ZN")
    mol.GetAtomWithIdx(0).SetProp("leaving_atom", "0")
    mol.AddConformer(Chem.Conformer(1))
    return mol


def test_minimal_cif_retains_distinct_ligand_subchain_and_alt_ids(tmp_path, cif_parser):
    path = tmp_path / "ligand.cif"
    path.write_text(
        _atom_cif(
            [
                "ATOM C CA ALA A Prot 1 . 2 3 4",
                "HETATM ZN ZN ZN B Lig . A 5 6 7",
                "HETATM ZN ZN ZN B Lig . B 8 9 10",
            ],
            include_alt=True,
        )
    )
    with pytest.warns(UserWarning, match="observed residues"):
        parsed = cif_parser(
            str(path), mols={"ALA": _make_ala_mol(), "ZN": _make_ion_mol()}
        )

    assert parsed.sequences == {"Prot": "A"}
    assert parsed.data.chains["name"].tolist() == ["Prot", "Lig"]
    assert parsed.data.residues["name"].tolist() == ["ALA", "ZN"]
    assert len(parsed.data.ensemble) == 1
    np.testing.assert_allclose(
        parsed.data.atoms["coords"][parsed.data.atoms["is_present"]],
        [[2, 3, 4], [5, 6, 7]],
    )


@pytest.mark.parametrize(
    "rows, error_fragment",
    [
        (
            ["HETATM ZN ZN ZN B First . 5 6 7", "HETATM ZN ZN ZN B Second . 8 9 10"],
            "distinct author residue IDs",
        ),
        (
            ["HETATM ZN ZN ZN B Lig . 5 6 7", "HETATM ZN ZN ZN B Lig . 8 9 10"],
            "same alternate location",
        ),
        (
            ["ATOM C CA ALA A Label 1 2 3 4", "HETATM ZN ZN ZN A Label . 5 6 7"],
            "both polymer and nonpolymer",
        ),
    ],
    ids=["merged-labels", "duplicate-null-id", "mixed-label"],
)
def test_ambiguous_metadata_has_path_and_remedy(
    tmp_path, cif_parser, rows, error_fragment
):
    path = tmp_path / "ambiguous.cif"
    path.write_text(_atom_cif(rows))
    with pytest.raises(ValueError, match=error_fragment) as error:
        cif_parser(str(path))
    assert str(path) in str(error.value)


@pytest.mark.parametrize(
    "contents",
    [
        "",
        "HEADER    EMPTY TEMPLATE\nEND\n",
        "HETATM    1  O   HOH A   1       0.000   0.000   0.000  1.00 20.00           O\n",
        "ATOM      1  H   ALA A   1       0.000   0.000   0.000  1.00 20.00           H\n",
    ],
    ids=["empty", "header", "water", "hydrogen"],
)
def test_empty_pdb_has_original_source_path(tmp_path, contents):
    from boltz.data.parse.pdb import parse_pdb

    path = tmp_path / "empty.pdb"
    path.write_text(contents)
    with pytest.raises(ValueError, match="contains no models") as error:
        parse_pdb(str(path))
    assert str(error.value) == f"PDB file {path} contains no models"


def test_empty_pdb_assembly_has_original_source_path(tmp_path):
    from boltz.data.parse.pdb import parse_pdb

    path = tmp_path / "empty-assembly.pdb"
    path.write_text("""\
REMARK 350 BIOMOLECULE: 1
REMARK 350 APPLY THE FOLLOWING TO CHAINS: B
REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000
REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000
REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000
SEQRES   1 A    1  ALA
SEQRES   1 B    1  ALA
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
TER
ATOM      2  H   ALA B   1       1.000   0.000   0.000  1.00 20.00           H
TER
END
""")
    mols = {"ALA": _make_ala_mol()}
    parsed = parse_pdb(str(path), mols=mols, use_assembly=False)
    assert parsed.data.atoms["is_present"].sum() == 1
    with pytest.raises(ValueError, match="contains no models") as error:
        parse_pdb(str(path), mols=mols)
    assert str(error.value) == f"PDB file {path} contains no models"


def test_recovered_polymer_keeps_modified_residue(tmp_path, cif_parser):
    from boltz.data import const

    path = tmp_path / "modified.cif"
    path.write_text(
        _atom_cif(
            [
                "ATOM C CA ALA A X 1 1 2 3 1",
                "HETATM C CA MSE A X 2 4 5 6 1",
                "HETATM SE SE MSE A X 2 7 8 9 1",
                "ATOM C CA ALA A X 3 10 11 12 1",
            ],
            extra_tags=("label_entity_id",),
        )
        + _DECLARED_POLYMER
    )
    # Build a named MET reference with no CCD assets.
    met = Chem.RWMol()
    for name in const.ref_atoms["MET"]:
        index = met.AddAtom(Chem.Atom(name[0]))
        met.GetAtomWithIdx(index).SetProp("name", name)

    with pytest.warns(UserWarning, match="observed residues"):
        parsed = cif_parser(
            str(path), mols={"ALA": _make_ala_mol(), "MET": met.GetMol()}
        )

    assert parsed.sequences == {"X": "AXA"}
    assert parsed.data.residues["name"].tolist() == ["ALA", "MET", "ALA"]
    assert len(parsed.data.ensemble) == 1
    met_start = parsed.data.residues[1]["atom_idx"]
    sd = parsed.data.atoms[met_start + const.ref_atoms["MET"].index("SD")]
    assert sd["is_present"]
    np.testing.assert_allclose(sd["coords"], [7, 8, 9])


def test_missing_author_residue_cells_use_distinct_label_numbers(tmp_path, cif_parser):
    import gemmi

    doc = gemmi.cif.read_string(_DIMER_CIF)
    block = doc.sole_block()
    atoms = block.get_mmcif_category("_atom_site.", raw=True)
    # A and B have the same author chain, but distinct label residue numbers.
    # The absent atom ID forces the file through coordinate normalization.
    del atoms["id"]
    atoms["auth_asym_id"] = ["Auth"] * 10
    atoms["auth_comp_id"] = ["?"] * 10
    atoms["auth_seq_id"] = ["?"] * 5 + ["."] * 5
    atoms["label_seq_id"] = ["1"] * 5 + ["2"] * 5
    block.set_mmcif_category("_atom_site.", atoms, raw=True)
    path = tmp_path / "label-numbers.cif"
    doc.write_file(str(path))

    parsed = cif_parser(str(path), mols={"ALA": _make_ala_mol()})

    assert parsed.sequences == {"A": "A", "B": "A"}
    assert parsed.data.chains["name"].tolist() == ["A", "B"]
    assert parsed.data.residues["is_present"].all()
    assert parsed.data.atoms["is_present"].sum() == len(atoms["label_seq_id"])


def test_distinct_labels_in_same_author_chain_are_typed_independently(
    tmp_path, cif_parser
):
    path = tmp_path / "shared-author-chain.cif"
    path.write_text(
        _atom_cif(
            [
                "HETATM ZN ZN ZN A Lig 1 1 2 3",
                "ATOM C CA ALA A Prot 2 4 5 6",
            ]
        )
    )
    with pytest.warns(UserWarning, match="observed residues"):
        parsed = cif_parser(
            str(path), mols={"ALA": _make_ala_mol(), "ZN": _make_ion_mol()}
        )

    assert parsed.sequences == {"Prot": "A"}
    assert parsed.data.chains["name"].tolist() == ["Lig", "Prot"]
    np.testing.assert_allclose(
        parsed.data.atoms["coords"][parsed.data.atoms["is_present"]],
        [[1, 2, 3], [4, 5, 6]],
    )


def test_empty_assembly_has_source_path(tmp_path, cif_parser):
    import gemmi

    document = gemmi.cif.read_string(_DIMER_CIF)
    block = document.sole_block()
    atoms = block.get_mmcif_category("_atom_site.", raw=True)
    atoms["type_symbol"][5:] = ["H"] * 5
    block.set_mmcif_category("_atom_site.", atoms, raw=True)
    structure = gemmi.make_structure_from_block(block)
    assembly = gemmi.Assembly("1")
    assembly.author_determined = True
    generator = gemmi.Assembly.Gen()
    generator.subchains = ["B"]
    operator = gemmi.Assembly.Operator()
    operator.name = "1"
    operator.type = "identity operation"
    generator.operators.append(operator)
    assembly.generators.append(generator)
    structure.assemblies.append(assembly)
    path = tmp_path / "empty-assembly.cif"
    structure.make_mmcif_document().write_file(str(path))

    parsed = cif_parser(str(path), mols={"ALA": _make_ala_mol()}, use_assembly=False)
    assert parsed.data.chains["name"].tolist() == ["A", "B"]
    with pytest.raises(ValueError, match="contains no models") as error:
        cif_parser(str(path), mols={"ALA": _make_ala_mol()})
    assert str(path) in str(error.value)


@pytest.mark.parametrize(
    "reverse", [False, True], ids=["protein-first", "protein-last"]
)
@pytest.mark.parametrize(
    ("second_row", "kind", "second_type"),
    [
        ("HETATM ZN ZN ZN B Lig . 5 6 7 1", "entity", "NonPolymer"),
        ("ATOM P P DA B Dna 1 5 6 7 1", "polymer", "Dna"),
    ],
    ids=["polymer-ligand", "peptide-dna"],
)
def test_incompatible_inferred_types_with_shared_entity_id(
    tmp_path, cif_parser, reverse, second_row, kind, second_type
):
    rows = ["ATOM C CA ALA A Prot 1 2 3 4 1", second_row]
    if reverse:
        rows.reverse()
    path = tmp_path / "conflicting-entity.cif"
    path.write_text(_atom_cif(rows, extra_tags=("label_entity_id",)))

    with pytest.raises(
        ValueError, match=f"incompatible {kind} types for entity '1'"
    ) as error:
        cif_parser(str(path), mols={"ALA": _make_ala_mol(), "ZN": _make_ion_mol()})
    assert str(path) in str(error.value)
    assert second_type in str(error.value)


@pytest.mark.parametrize("sparse", [False, True], ids=["inferred", "sparse-model"])
def test_inferred_entity_type_accepts_multiple_subchains_and_models(
    tmp_path, cif_parser, sparse
):
    path = tmp_path / "shared-entity.cif"
    model_two_group = "HETATM" if sparse else "ATOM"
    declaration = "_entity.id 1\n_entity.type polymer\n" if sparse else ""
    path.write_text(
        _atom_cif(
            [
                "ATOM C CA ALA A A 1 1 2 3 1 1",
                "ATOM C CA ALA B B 1 4 5 6 1 1",
                f"{model_two_group} C CA ALA A A 1 7 8 9 1 2",
                f"{model_two_group} C CA ALA B B 1 10 11 12 1 2",
            ],
            extra_tags=("label_entity_id", "pdbx_PDB_model_num"),
        )
        + declaration
    )

    with pytest.warns(UserWarning, match="observed residues"):
        parsed = cif_parser(str(path), mols={"ALA": _make_ala_mol()})

    assert parsed.sequences == {"A": "A", "B": "A"}
    assert parsed.data.chains["entity_id"].tolist() == [0, 0]
    assert len(parsed.data.ensemble) == 2
    for ensemble, expected in zip(
        parsed.data.ensemble,
        ([[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]),
        strict=True,
    ):
        start = ensemble["atom_coord_idx"]
        stop = start + ensemble["atom_num"]
        np.testing.assert_allclose(
            parsed.data.coords["coords"][start:stop][parsed.data.atoms["is_present"]],
            expected,
        )


_DECLARED_POLYMER = "_entity.id 1\n_entity.type polymer\n"
_DECLARED_PEPTIDE = (
    _DECLARED_POLYMER
    + "_entity_poly.entity_id 1\n_entity_poly.type 'polypeptide(L)'\n"
    + "_struct_asym.id Prot\n_struct_asym.entity_id 1\n"
)


@pytest.mark.parametrize(
    "reverse", [False, True], ids=["protein-first", "protein-last"]
)
def test_inferred_polymer_identity_needs_support_for_each_label(
    tmp_path, cif_parser, reverse
):
    rows = [
        "ATOM C CA ALA A Prot 1 2 3 4 1",
        "HETATM ZN ZN ZN B Lig . 5 6 7 1",
    ]
    if reverse:
        rows.reverse()
    path = tmp_path / "unsupported-label.cif"
    path.write_text(
        _atom_cif(rows, extra_tags=("label_entity_id",)) + _DECLARED_POLYMER
    )

    with pytest.raises(
        ValueError, match="no matching polymer type for entity '1'"
    ) as error:
        cif_parser(str(path), mols={"ALA": _make_ala_mol(), "ZN": _make_ion_mol()})
    assert str(path) in str(error.value)
    assert "subchain 'Lig'" in str(error.value)


@pytest.mark.parametrize(
    ("recovered_row", "reason", "label"),
    [
        ("HETATM ZN ZN ZN B Lig . 5 6 7 1", "no matching polymer type", "Lig"),
        ("ATOM P P DA B Dna 1 5 6 7 1", "incompatible polymer types", "Dna"),
    ],
    ids=["unsupported-new-label", "contradictory-new-label"],
)
def test_declared_polymer_subtype_checks_new_membership(
    tmp_path, cif_parser, recovered_row, reason, label
):
    path = tmp_path / "incomplete-asym.cif"
    rows = ["ATOM C CA ALA A Prot 1 2 3 4 1", recovered_row]
    path.write_text(
        _atom_cif(rows, extra_tags=("label_entity_id",)) + _DECLARED_PEPTIDE
    )

    with pytest.raises(ValueError, match=f"{reason} for entity '1'") as error:
        cif_parser(str(path), mols={"ALA": _make_ala_mol(), "ZN": _make_ion_mol()})
    assert str(path) in str(error.value)
    assert f"subchain '{label}'" in str(error.value)


@pytest.mark.parametrize("entity_type", ["non-polymer", "branched"])
def test_declared_nonpolymer_rejects_new_polymer_membership(
    tmp_path, cif_parser, entity_type
):
    path = tmp_path / "incomplete-nonpolymer-asym.cif"
    rows = [
        "HETATM ZN ZN ZN B Lig . 5 6 7 1",
        "ATOM C CA ALA A Prot 1 2 3 4 1",
    ]
    path.write_text(
        _atom_cif(rows, extra_tags=("label_entity_id",))
        + f"_entity.id 1\n_entity.type {entity_type}\n"
        + "_struct_asym.id Lig\n_struct_asym.entity_id 1\n"
    )

    with pytest.raises(
        ValueError, match="incompatible entity types for entity '1'"
    ) as error:
        cif_parser(str(path), mols={"ALA": _make_ala_mol(), "ZN": _make_ion_mol()})
    assert str(path) in str(error.value)
    assert "PeptideL polymer (subchain 'Prot')" in str(error.value)


@pytest.mark.parametrize(
    "sparse_first", [False, True], ids=["sparse-last", "sparse-first"]
)
def test_new_polymer_membership_can_get_support_from_any_model(
    tmp_path, cif_parser, sparse_first
):
    from boltz.data import const

    path = tmp_path / "supported-new-label.cif"
    rows = []
    for i, sparse in enumerate((sparse_first, not sparse_first), start=1):
        group = "HETATM" if sparse else "ATOM"
        rows.extend(
            [
                f"ATOM C CA ALA A Prot 1 1 2 {i} 1 {i}",
                f"{group} C CA ALA B Copy 1 4 5 {i} 1 {i}",
            ]
        )
    path.write_text(
        _atom_cif(rows, extra_tags=("label_entity_id", "pdbx_PDB_model_num"))
        + _DECLARED_PEPTIDE
    )

    with pytest.warns(UserWarning, match="observed residues"):
        parsed = cif_parser(str(path), mols={"ALA": _make_ala_mol()})

    assert parsed.sequences == {"Prot": "A", "Copy": "A"}
    assert parsed.data.chains["name"].tolist() == ["Prot", "Copy"]
    assert (
        parsed.data.chains["mol_type"].tolist() == [const.chain_type_ids["PROTEIN"]] * 2
    )
    assert parsed.data.chains["entity_id"].tolist() == [0, 0]
    assert len(parsed.data.ensemble) == 2


@pytest.mark.parametrize(
    "reverse", [False, True], ids=["protein-first", "protein-last"]
)
@pytest.mark.parametrize(
    "numbered", [False, True], ids=["unnumbered-ion", "numbered-ion"]
)
def test_declared_polymer_rejects_mixed_subchain(
    tmp_path, cif_parser, reverse, numbered
):
    polymer_number = 2 if numbered and reverse else 1
    ion_number = (1 if reverse else 2) if numbered else "."
    rows = [
        f"ATOM C CA ALA A Prot {polymer_number} 2 3 4 1",
        f"HETATM ZN ZN ZN A Prot {ion_number} 5 6 7 1",
    ]
    if reverse:
        rows.reverse()
    path = tmp_path / "mixed-polymer-label.cif"
    path.write_text(
        _atom_cif(rows, extra_tags=("label_entity_id",)) + _DECLARED_POLYMER
    )

    with pytest.raises(ValueError, match="both polymer and nonpolymer") as error:
        cif_parser(str(path), mols={"ALA": _make_ala_mol(), "ZN": _make_ion_mol()})
    assert str(path) in str(error.value)
    assert "subchain 'Prot'" in str(error.value)


def test_declared_polymer_without_any_subtype_evidence_still_skips_label(
    tmp_path, cif_parser
):
    path = tmp_path / "untyped-polymer.cif"
    path.write_text(
        _atom_cif(["HETATM ZN ZN ZN B Lig . 5 6 7 1"], extra_tags=("label_entity_id",))
        + _DECLARED_POLYMER
    )

    with pytest.raises(ValueError, match="^No chains parsed!$"):
        cif_parser(str(path), mols={"ZN": _make_ion_mol()})
