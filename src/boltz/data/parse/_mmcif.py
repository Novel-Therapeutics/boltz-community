"""Shared Gemmi preparation for the two mmCIF template readers."""

import warnings

import gemmi


class _NoModelsError(ValueError):
    """The source has no usable coordinate models."""

    def __init__(self, path: str, file_format: str = "CIF") -> None:
        super().__init__(f"{file_format} file {path} contains no models")


def _supply_atom_site_columns(block: gemmi.cif.Block, row_count: int) -> bool:
    """Fill missing required tags while preserving the raw deposited values."""
    prefix = "_atom_site."
    defaults = {
        "id": lambda: [str(i + 1) for i in range(row_count)],
        "label_alt_id": lambda: ["."] * row_count,
        "label_asym_id": lambda: list(block.find_values(prefix + "auth_asym_id")),
    }
    missing = {
        key: values()
        for key, values in defaults.items()
        if not block.find_values(prefix + key)
    }
    if not missing:
        return False

    columns = block.get_mmcif_category(prefix, raw=True)
    columns.update({key: values for key, values in missing.items() if values})
    block.set_mmcif_category(prefix, columns, raw=True)
    return True


def _supply_entity_records(block: gemmi.cif.Block) -> tuple[dict[str, str], bool]:
    """Provide entity records Gemmi needs to read deposited types and sequences."""
    asym_entities = {
        row.str(0): row.str(1)
        for row in block.find("_struct_asym.", ["id", "entity_id"])
        if row.str(0) and row.str(1)
    }
    entity_ids = {
        gemmi.cif.as_string(value) for value in block.find_values("_entity.id")
    }
    referenced = dict.fromkeys(asym_entities.values())
    for tag in ("_entity_poly.entity_id", "_entity_poly_seq.entity_id"):
        for value in block.find_values(tag):
            referenced[gemmi.cif.as_string(value)] = None
    missing = [
        gemmi.cif.quote(name) for name in referenced if name and name not in entity_ids
    ]
    if missing:
        columns = block.get_mmcif_category("_entity.", raw=True)
        id_tag = next((tag for tag in columns if tag.lower() == "id"), None)
        if id_tag is None:
            columns = {"id": missing}
        else:
            for tag, values in columns.items():
                values.extend(missing if tag == id_tag else ["?"] * len(missing))
        block.set_mmcif_category("_entity.", columns, raw=True)
    return asym_entities, bool(missing)


def _prefer_author(author: str | None, label: str | None) -> str:
    """Match Gemmi's treatment of absent columns and unquoted null cells."""
    raw = label if author is None or gemmi.cif.is_null(author) else author
    return gemmi.cif.as_string(raw) if raw is not None else ""


def _check_residue_ids(block: gemmi.cif.Block, path: str) -> None:
    """Reject distinct labels that Gemmi would merge under an author residue ID."""
    atoms = block.find(
        "_atom_site.",
        [
            "label_asym_id",
            "?auth_asym_id",
            "?label_comp_id",
            "?auth_comp_id",
            "?label_seq_id",
            "?auth_seq_id",
            "?pdbx_PDB_ins_code",
            "?pdbx_PDB_model_num",
            "?label_entity_id",
        ],
    )
    previous_chain = None
    labels = {}
    for row in atoms:
        (
            label_chain,
            auth_chain,
            label_comp,
            auth_comp,
            label_seq,
            auth_seq,
            ins,
            model,
            entity,
        ) = (row.get(i) for i in range(9))
        chain = (model, _prefer_author(auth_chain, label_chain))
        if chain != previous_chain:
            labels.clear()
            previous_chain = chain

        comp = _prefer_author(auth_comp, label_comp)
        seq = _prefer_author(auth_seq, label_seq)
        insertion = _prefer_author(ins, None)
        if seq:
            if not seq[-1].isalpha():
                seq += insertion
            residue_id = str(gemmi.SeqId(seq))
        else:
            residue_id = insertion.lower()
        key = comp, residue_id
        label = tuple(_prefer_author(v, None) for v in (label_chain, label_seq, entity))
        known = labels.setdefault(key, label)
        if any(a and b and a != b for a, b in zip(known, label, strict=True)):
            msg = (
                f"CIF file {path} has ambiguous residue identifiers in chain "
                f"{chain[1]!r}; provide distinct author residue IDs for distinct labels"
            )
            raise ValueError(msg)
        if known != label:
            labels[key] = tuple(a or b for a, b in zip(known, label, strict=True))


def _check_unnumbered_atoms(structure: gemmi.Structure, path: str) -> None:
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.seqid.num is not None:
                    continue
                atom_ids = {(atom.name, atom.altloc) for atom in residue}
                if len(atom_ids) < len(residue):
                    msg = (
                        f"CIF file {path} has ambiguous residue identifiers in "
                        f"subchain {residue.subchain!r}; provide residue numbers "
                        "for repeated atoms at the same alternate location"
                    )
                    raise ValueError(msg)


def _check_nonpolymer_membership(
    entity: gemmi.Entity, span: gemmi.ResidueSpan, path: str
) -> None:
    """Check new memberships before declared types can hide polymer evidence."""
    if entity.entity_type not in {
        gemmi.EntityType.NonPolymer,
        gemmi.EntityType.Branched,
    }:
        return
    if not any(len(residue) for residue in span):
        return
    subtype = span.check_polymer_type()
    if subtype != gemmi.PolymerType.Unknown:
        msg = (
            f"CIF file {path} has incompatible entity types "
            f"for entity {entity.name!r}: {entity.entity_type.name} and "
            f"{subtype.name} polymer (subchain {span.subchain_id()!r}); "
            "supply separate label_entity_id values"
        )
        raise ValueError(msg)


def _infer_residue_types(
    spans: list[gemmi.ResidueSpan],
    entities: dict[str, gemmi.Entity],
    memberships: dict[str, str],
    path: str,
) -> None:
    """Validate declared types and classify unresolved subchains with Gemmi."""
    unknown = gemmi.EntityType.Unknown
    polymer = gemmi.EntityType.Polymer
    to_classify = []
    for span in spans:
        name = memberships.get(span.subchain_id()) or span[0].entity_id
        entity = entities.get(name)
        if entity is None or entity.entity_type == unknown:
            if entity is None or not entity.full_sequence:
                to_classify.append((span, unknown))
                continue
            entity.entity_type = polymer
        if entity.entity_type == polymer:
            to_classify.append((span, polymer))
            continue
        _check_nonpolymer_membership(entity, span, path)
        for residue in span:
            residue.entity_type = entity.entity_type

    if not to_classify:
        return

    _classify_subchains(to_classify, path)


def _classify_subchains(
    subchains: list[tuple[gemmi.ResidueSpan, gemmi.EntityType]], path: str
) -> None:
    # Gemmi infers one polymer per author chain. An author chain can contain
    # several label subchains. Type each affected subchain in isolation so its
    # own evidence survives, including a mixed span under a declared polymer.
    model = gemmi.Model(1)
    for index, (span, _) in enumerate(subchains):
        chain = gemmi.Chain(str(index))
        for residue in span:
            chain.add_residue(residue)
        model.add_chain(chain)
    inference = gemmi.Structure()
    inference.add_model(model)
    inference.add_entity_types(overwrite=True)
    for (span, declared), chain in zip(subchains, inference[0], strict=True):
        if declared == gemmi.EntityType.Polymer:
            _inferred_entity_type(chain.whole(), path)
        for residue, typed in zip(span, chain, strict=True):
            residue.entity_type = (
                typed.entity_type if declared == gemmi.EntityType.Unknown else declared
            )


def _infer_subchain_ids(structure: gemmi.Structure) -> None:
    """Use Gemmi's subchain names only for residues that lack a label."""
    residues = [
        (res, res.subchain) for model in structure for chain in model for res in chain
    ]
    if all(label for _, label in residues):
        return

    structure.assign_subchains()
    deposited_labels = {label for _, label in residues if label}
    inferred_labels = {}
    for residue, label in residues:
        if not label:
            inferred = residue.subchain
            if inferred not in inferred_labels:
                label = inferred
                while label in deposited_labels:
                    label += "_"
                inferred_labels[inferred] = label
            label = inferred_labels[inferred]
        residue.subchain = label


def _inferred_entity_type(span: gemmi.ResidueSpan, path: str) -> gemmi.EntityType:
    """Check that a subchain does not contain separate polymer and ligand residues."""
    types = [residue.entity_type for residue in span if len(residue)]
    if gemmi.EntityType.Polymer not in types:
        return types[0] if types else gemmi.EntityType.Unknown

    # Gemmi's chain heuristic can include a buffer ion in a polymer depending
    # on row order and numbering. Its tabulated buffer class still identifies
    # those HETATM components independently of the inferred chain type.
    has_nonpolymer = any(
        kind in {gemmi.EntityType.NonPolymer, gemmi.EntityType.Branched}
        for kind in types
    )
    has_buffer = any(
        len(residue)
        and residue.het_flag == "H"
        and gemmi.find_tabulated_residue(residue.name).kind == gemmi.ResidueKind.BUF
        for residue in span
    )
    if has_nonpolymer or (
        has_buffer and span.check_polymer_type() != gemmi.PolymerType.Unknown
    ):
        msg = (
            f"CIF file {path} has both polymer and nonpolymer residues in "
            f"subchain {span.subchain_id()!r}; supply separate label_asym_id values"
        )
        raise ValueError(msg)
    return gemmi.EntityType.Polymer


def _merge_inferred_entity_type(
    entity: gemmi.Entity, inferred: gemmi.EntityType, label: str, path: str
) -> None:
    """Combine concrete entity type evidence across recovered subchains."""
    unknown = gemmi.EntityType.Unknown
    if entity.entity_type == unknown:
        entity.entity_type = inferred
    elif inferred != unknown and inferred != entity.entity_type:
        msg = (
            f"CIF file {path} has incompatible entity types "
            f"for entity {entity.name!r}: {entity.entity_type.name} and "
            f"{inferred.name} (subchain {label!r})"
        )
        raise ValueError(msg)


def _check_polymer_support(
    support: dict[str, set[gemmi.PolymerType]],
    entities: dict[str, gemmi.Entity],
    memberships: dict[str, str],
    path: str,
) -> None:
    """Require evidence in at least one model for each recovered polymer label."""
    for label, subtypes in support.items():
        entity = entities[memberships[label]]
        expected = entity.polymer_type
        if expected == gemmi.PolymerType.Unknown:
            continue
        incompatible = sorted(kind.name for kind in subtypes if kind != expected)
        if incompatible:
            msg = (
                f"CIF file {path} has incompatible polymer types "
                f"for entity {entity.name!r}: {expected.name} and "
                f"{', '.join(incompatible)} (subchain {label!r})"
            )
            raise ValueError(msg)
        if expected not in subtypes:
            msg = (
                f"CIF file {path} has no matching polymer type for entity "
                f"{entity.name!r} (subchain {label!r}, expected {expected.name}); "
                "supply separate label_entity_id values"
            )
            raise ValueError(msg)


def _recover_entities(  # noqa: C901, PLR0912
    structure: gemmi.Structure, asym_entities: dict[str, str], path: str
) -> bool:
    """Recover missing mappings and types without deduplicating declared entities."""
    entities = {entity.name: entity for entity in structure.entities}
    memberships = {
        subchain: entity.name
        for entity in structure.entities
        for subchain in entity.subchains
    }
    unknown = gemmi.EntityType.Unknown
    polymer = gemmi.EntityType.Polymer
    unknown_polymer = gemmi.PolymerType.Unknown
    complete = {
        label
        for label, name in memberships.items()
        if label
        and entities[name].entity_type != unknown
        and (
            entities[name].entity_type != polymer
            or entities[name].polymer_type != unknown_polymer
        )
    }
    spans = [span for model in structure for span in model.subchains()]
    if all(span.subchain_id() in complete for span in spans):
        return False

    # The atom_site entity IDs can supply memberships that Gemmi did not attach
    # when struct_asym is incomplete. Propagate declared types before inference.
    memberships.update(
        {
            label: name
            for label, name in asym_entities.items()
            if label not in memberships
        }
    )
    for span in spans:
        label = span.subchain_id()
        if label and span[0].entity_id:
            memberships.setdefault(label, span[0].entity_id)

    incomplete = [span for span in spans if span.subchain_id() not in complete]
    _infer_residue_types(incomplete, entities, memberships, path)
    if any(not span.subchain_id() for span in spans):
        _infer_subchain_ids(structure)
        spans = [span for model in structure for span in model.subchains()]

    occupied = (
        entities.keys() | memberships.values() | {span[0].entity_id for span in spans}
    )
    new_entities = []
    polymer_support: dict[str, set[gemmi.PolymerType]] = {}
    for span in spans:
        label = span.subchain_id()
        if label in complete:
            continue
        name = memberships.get(label) or span[0].entity_id
        if not name:
            name = f"inferred:{label}"
            while name in occupied:
                name += "_"
            occupied.add(name)
        memberships[label] = name

        entity = entities.get(name)
        if entity is None:
            entity = gemmi.Entity(name)
            entities[name] = entity
            new_entities.append(entity)
        inferred = _inferred_entity_type(span, path)
        _merge_inferred_entity_type(entity, inferred, label, path)
        if inferred == polymer:
            # The complete labels were skipped above. Each recovered polymer
            # label needs its own evidence, even when the subtype is declared.
            evidence = polymer_support.setdefault(label, set())
            subtype = span.check_polymer_type()
            if subtype != unknown_polymer:
                evidence.add(subtype)
                if entity.polymer_type == unknown_polymer:
                    entity.polymer_type = subtype
        if label not in entity.subchains:
            entity.subchains = [*entity.subchains, label]

    _check_polymer_support(polymer_support, entities, memberships, path)
    # Append only after the existing entity references above are no longer used.
    structure.entities.extend(new_entities)
    return True


def _prepare_mmcif(
    path: str, use_assembly: bool
) -> tuple[gemmi.cif.Block, gemmi.Structure]:
    document = gemmi.cif.read(str(path))
    coordinate_tags = ("Cartn_x", "Cartn_y", "Cartn_z")
    for block in document:
        coordinates = block.find("_atom_site.", coordinate_tags)
        if len(coordinates):
            break
    else:
        raise _NoModelsError(path)

    supplied_columns = _supply_atom_site_columns(block, len(coordinates))
    asym_entities, supplied_entities = _supply_entity_records(block)
    structure = gemmi.make_structure_from_block(block)
    if not len(structure):
        raise _NoModelsError(path)

    structure.merge_chain_parts()
    structure.remove_waters()
    structure.remove_hydrogens()
    if structure[0].count_atom_sites() == 0:
        raise _NoModelsError(path)

    recovered_entities = _recover_entities(structure, asym_entities, path)
    if supplied_columns or supplied_entities or recovered_entities:
        _check_residue_ids(block, path)
        _check_unnumbered_atoms(structure, path)

    structure.remove_alternative_conformations()
    structure.remove_empty_chains()

    if use_assembly and structure.assemblies:
        structure.transform_to_assembly(
            structure.assemblies[0].name, how=gemmi.HowToNameCopiedChain.AddNumber
        )
    if not len(structure) or structure[0].count_atom_sites() == 0:
        raise _NoModelsError(path)

    return block, structure


def _align_polymer_sequence(
    sequence: list[str],
    polymer: gemmi.ResidueSpan,
    polymer_type: gemmi.PolymerType,
    chain_id: str,
) -> tuple[list[str], str]:
    # Ignore microheterogeneities (pick first).
    sequence = [gemmi.Entity.first_mon(item) for item in sequence]
    polymer_sequence = [res.name for res in polymer]
    if not sequence:
        warnings.warn(
            f"No polymer sequence is available for chain {chain_id}; using observed "
            "residues only. Missing residues cannot be inferred from this template.",
            UserWarning,
            stacklevel=3,
        )
        sequence = polymer_sequence

    alignment = gemmi.align_sequence_to_polymer(
        sequence, polymer, polymer_type, gemmi.AlignmentScoring()
    ).match_string
    if len(alignment) > len(sequence):
        if polymer_sequence != sequence:
            sequence = polymer_sequence
            alignment = gemmi.align_sequence_to_polymer(
                sequence, polymer, polymer_type, gemmi.AlignmentScoring()
            ).match_string
        if len(alignment) > len(sequence):
            msg = (
                f"Alignment length exceeds sequence length for chain {chain_id}: "
                f"{len(alignment)} > {len(sequence)}"
            )
            raise ValueError(msg)
    return sequence, alignment
