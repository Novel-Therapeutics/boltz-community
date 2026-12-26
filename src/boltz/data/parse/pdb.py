from tempfile import NamedTemporaryFile
from typing import Optional

import gemmi
from rdkit.Chem.rdchem import Mol

from boltz.data.parse._mmcif import _NoModelsError
from boltz.data.parse.mmcif import ParsedStructure, parse_mmcif


def parse_pdb(
    path: str,
    mols: Optional[dict[str, Mol]] = None,
    moldir: Optional[str] = None,
    use_assembly: bool = True,
    compute_interfaces: bool = True,
) -> ParsedStructure:
    structure = gemmi.read_structure(str(path))
    if not len(structure) or structure[0].count_atom_sites() == 0:
        raise _NoModelsError(path, "PDB")

    with NamedTemporaryFile(suffix=".cif") as tmp_cif_file:
        tmp_cif_path = tmp_cif_file.name
        structure.setup_entities()

        subchain_counts, subchain_renaming = {}, {}
        # All models must use the same subchain IDs as the entity metadata.
        for model in structure:
            for chain in model:
                for res in chain:
                    if res.subchain not in subchain_renaming:
                        count = subchain_counts.get(chain.name, 0) + 1
                        subchain_counts[chain.name] = count
                        subchain_renaming[res.subchain] = chain.name + str(count)
                    res.subchain = subchain_renaming[res.subchain]
        for entity in structure.entities:
            entity.subchains = [
                subchain_renaming[subchain] for subchain in entity.subchains
            ]

        doc = structure.make_mmcif_document()
        doc.write_file(tmp_cif_path)

        try:
            return parse_mmcif(
                path=tmp_cif_path,
                mols=mols,
                moldir=moldir,
                use_assembly=use_assembly,
                compute_interfaces=compute_interfaces,
            )
        except _NoModelsError:
            # The temporary CIF disappears when this context exits.
            raise _NoModelsError(path, "PDB") from None
