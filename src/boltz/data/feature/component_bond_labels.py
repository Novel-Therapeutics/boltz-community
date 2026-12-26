"""Match modified-polymer token diagonals to their historical Boltz-2 labels."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator

import numpy as np

from boltz.data import const
from boltz.data.types import Tokenized

_POLYMER_TYPES = {const.chain_type_ids[name] for name in ("PROTEIN", "DNA", "RNA")}


def graph_fingerprint(
    names: Iterable[str], edges: Iterable[tuple[str, str, int]]
) -> str:
    """Hash the retained atom names and distinct undirected typed edges."""
    ordered_edges = sorted({(min(a, b), max(a, b), kind) for a, b, kind in edges})
    graph = json.dumps([sorted(names), ordered_edges], separators=(",", ":"))
    return hashlib.sha256(graph.encode("ascii")).hexdigest()


def _has_fields(rows: object, **fields: str) -> bool:
    return (
        isinstance(rows, np.ndarray)
        and rows.ndim == 1
        and rows.dtype.fields is not None
        and all(
            key in rows.dtype.fields and rows.dtype[key].kind in kinds
            for key, kinds in fields.items()
        )
    )


def verified_component_diagonals(
    data: Tokenized, ordinary_diagonals: dict[int, list[int]]
) -> Iterator[tuple[int, int]]:
    """Yield local row indices and v1 labels for complete, matching graphs."""
    if not ordinary_diagonals:
        return

    from boltz.data._component_bond_labels_v1 import COMPONENT_BOND_LABELS_V1

    tokens = data.tokens
    if not _has_fields(tokens, res_name="U", atom_idx="iu", atom_num="iu"):
        return
    structure = getattr(data, "structure", None)
    atoms = getattr(structure, "atoms", None)
    raw_bonds = getattr(structure, "bonds", None)
    if not _has_fields(atoms, name="U") or not _has_fields(
        raw_bonds, atom_1="iu", atom_2="iu", type="iu"
    ):
        return

    atom_names = atoms["name"]
    candidates = {}
    owners = {}
    overlapping = set()
    for index in ordinary_diagonals:
        token = tokens[index]
        if not token["modified"] or token["mol_type"] not in _POLYMER_TYPES:
            continue
        reference = COMPONENT_BOND_LABELS_V1.get(token["res_name"])
        if reference is None:
            continue

        # Atom offsets remain in full-structure coordinates in cropped inputs.
        start = int(token["atom_idx"])
        stop = start + int(token["atom_num"])
        if not 0 <= start < stop <= len(atom_names):
            continue
        names = atom_names[start:stop].tolist()
        if len(set(names)) != len(names):
            continue
        candidates[index] = (names, reference)
        for atom in range(start, stop):
            owner = owners.setdefault(atom, index)
            if owner != index:
                overlapping.update((index, owner))

    for index in overlapping:
        del candidates[index]
    if not candidates:
        return

    # Index candidate atom offsets once, then scan structure bonds once.
    edges = {index: set() for index in candidates}
    raw_counts = {index: Counter() for index in candidates}
    explicit_type = const.bond_type_ids["COVALENT"]
    for a, b, kind in zip(raw_bonds["atom_1"], raw_bonds["atom_2"], raw_bonds["type"]):
        index = owners.get(a)
        if index not in candidates or owners.get(b) != index or kind == explicit_type:
            continue
        name_a, name_b = sorted((str(atom_names[a]), str(atom_names[b])))
        label = int(kind) + 1
        edges[index].add((name_a, name_b, label))
        raw_counts[index][label] += 1

    for index, (names, (fingerprint, label)) in candidates.items():
        named_edges = edges[index]
        if not named_edges or graph_fingerprint(names, named_edges) != fingerprint:
            continue
        observed = Counter(ordinary_diagonals[index])
        distinct_counts = Counter(kind for _, _, kind in named_edges)
        # Token rows lose atom endpoints. They must account for every distinct
        # edge by type, with extra copies allowed only for raw duplicate edges.
        if distinct_counts <= observed <= raw_counts[index]:
            yield index, label
