from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from boltz.data import const
from boltz.data.types import MSA, MSADeletion, MSAResidue, MSASequence


def parse_csv(
    path: Path,
    max_seqs: Optional[int] = None,
) -> MSA:
    """Process a CSV MSA, retaining duplicate sequences with taxonomy keys.

    Parameters
    ----------
    path : Path
        The path to the CSV file.
    max_seqs : int, optional
        The maximum number of sequences.

    Returns
    -------
    MSA
        The MSA object.

    """
    return _parse_csv(path, max_seqs, keep_paired_duplicates=True)


def _parse_csv(
    path: Path,
    max_seqs: Optional[int] = None,
    *,
    keep_paired_duplicates: bool,
) -> MSA:
    """Parse CSV records with the caller's paired-sequence duplicate policy."""
    from pandas._libs.parsers import STR_NA_VALUES

    # Pandas 3.1 applies NA filtering after converters. Preserve sequence text
    # while retaining this pandas version's default missing-value rules for keys.
    data = pd.read_csv(
        path,
        converters={"sequence": str},
        keep_default_na=False,
        na_values={"key": set(STR_NA_VALUES)},
    )

    # Check columns
    if tuple(sorted(data.columns)) != ("key", "sequence"):
        msg = "Invalid CSV format, expected columns: ['sequence', 'key']"
        raise ValueError(msg)

    # Create taxonomy mapping
    visited = set()
    sequences = []
    deletions = []
    residues = []

    seq_idx = 0
    for line, key in zip(data["sequence"], data["key"]):
        line: str
        line = line.strip()  # noqa: PLW2901
        if not line:
            continue

        # Get taxonomy, if annotated
        taxonomy_id = -1
        if (str(key) != "nan") and (key is not None) and (key != ""):
            taxonomy_id = key

        # Skip if duplicate sequence
        str_seq = line.replace("-", "").upper()
        if str_seq not in visited:
            visited.add(str_seq)
        elif not keep_paired_duplicates or taxonomy_id == -1:
            # Native parsing retains paired duplicates; the engine omits them.
            continue

        # Process sequence
        residue = []
        deletion = []
        count = 0
        res_idx = 0
        for c in line:
            if c != "-" and c.islower():
                count += 1
                continue
            token = const.prot_letter_to_token[c]
            token = const.token_ids[token]
            residue.append(token)
            if count > 0:
                deletion.append((res_idx, count))
                count = 0
            res_idx += 1

        res_start = len(residues)
        res_end = res_start + len(residue)

        del_start = len(deletions)
        del_end = del_start + len(deletion)

        sequences.append((seq_idx, taxonomy_id, res_start, res_end, del_start, del_end))
        residues.extend(residue)
        deletions.extend(deletion)

        seq_idx += 1
        if (max_seqs is not None) and (seq_idx >= max_seqs):
            break

    # Create MSA object
    msa = MSA(
        residues=np.array(residues, dtype=MSAResidue),
        deletions=np.array(deletions, dtype=MSADeletion),
        sequences=np.array(sequences, dtype=MSASequence),
    )
    return msa
