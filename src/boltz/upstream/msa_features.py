"""Reviewed MSA input correction for the packaged Anthropic engine.

Derived from the pinned Boltz featurizerv2.construct_paired_msa, carried under
the MIT license in the repository LICENSE and the original Apache-2.0 notice
in _anthropic_engine/engine/third_party_licenses/Boltz.Apache-2.0.txt.
Original engine release: f4f62fa6592ae4938d49b1757bea0cfeff9f468e.

Modified by boltz-community: preserve the full chain deletion array while
iterating sequences (upstream #734). Pairing and sampling remain historical.
The source contract covers this derivative separately from immutable reference
files. Import only after the engine's featurizer loader has loaded its reference.
"""

from collections import deque

import numba
import numpy as np
import torch
from torch import Tensor

from boltz.data import const
from boltz.data.types import MSA, Tokenized

CORRECTION_ID = "msa-deletions-v1"


def corrected_pairing(reference):
    """Bind the corrected body to the verified reference's unchanged helpers."""
    dummy_msa = reference.dummy_msa
    prepare_msa_arrays = reference.prepare_msa_arrays

    def construct_paired_msa(  # noqa: C901, PLR0915, PLR0912
        data: Tokenized,
        random: np.random.Generator,
        max_seqs: int,
        max_pairs: int = 8192,
        max_total: int = 16384,
        random_subset: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pair the MSA data.

        Parameters
        ----------
        data : Tokenized
            The input data to the model.

        Returns
        -------
        Tensor
            The MSA data.
        Tensor
            The deletion data.
        Tensor
            Mask indicating paired sequences.

        """
        # Get unique chains (ensuring monotonicity in the order)
        assert np.all(np.diff(data.tokens["asym_id"], n=1) >= 0)
        chain_ids = np.unique(data.tokens["asym_id"])

        # Get relevant MSA, and create a dummy for chains without
        msa: dict[int, MSA] = {}
        for chain_id in chain_ids:
            # Get input sequence
            chain = data.structure.chains[chain_id]
            res_start = chain["res_idx"]
            res_end = res_start + chain["res_num"]
            residues = data.structure.residues[res_start:res_end]

            # Check if we have an MSA, and that the
            # first sequence matches the input sequence
            if chain_id in data.msa:
                # Set the MSA
                msa[chain_id] = data.msa[chain_id]

                # Run length and residue type checks
                first = data.msa[chain_id].sequences[0]
                first_start = first["res_start"]
                first_end = first["res_end"]
                msa_residues = data.msa[chain_id].residues
                first_residues = msa_residues[first_start:first_end]

                warning = "Warning: MSA does not match input sequence, creating dummy."
                if len(residues) == len(first_residues):
                    # If there is a mismatch, check if it is between MET & UNK
                    # If so, replace the first sequence with the input sequence.
                    # Otherwise, replace with a dummy MSA for this chain.
                    mismatches = residues["res_type"] != first_residues["res_type"]
                    if mismatches.sum().item():
                        idx = np.where(mismatches)[0]
                        is_met = residues["res_type"][idx] == const.token_ids["MET"]
                        is_unk = residues["res_type"][idx] == const.token_ids["UNK"]
                        is_msa_unk = (
                            first_residues["res_type"][idx] == const.token_ids["UNK"]
                        )
                        if (np.all(is_met) and np.all(is_msa_unk)) or np.all(is_unk):
                            msa_residues[first_start:first_end]["res_type"] = residues[
                                "res_type"
                            ]
                        else:
                            print(
                                warning,
                                "1",
                                residues["res_type"],
                                first_residues["res_type"],
                                data.record.id,
                            )
                            msa[chain_id] = dummy_msa(residues)
                else:
                    print(
                        warning,
                        "2",
                        residues["res_type"],
                        first_residues["res_type"],
                        data.record.id,
                    )
                    msa[chain_id] = dummy_msa(residues)
            else:
                msa[chain_id] = dummy_msa(residues)

        # Map taxonomies to (chain_id, seq_idx)
        taxonomy_map: dict[str, list] = {}
        for chain_id, chain_msa in msa.items():
            sequences = chain_msa.sequences
            sequences = sequences[sequences["taxonomy"] != -1]
            for sequence in sequences:
                seq_idx = sequence["seq_idx"]
                taxon = sequence["taxonomy"]
                taxonomy_map.setdefault(taxon, []).append((chain_id, seq_idx))

        # Remove taxonomies with only one sequence and sort by the
        # number of chain_id present in each of the taxonomies
        taxonomy_map = {k: v for k, v in taxonomy_map.items() if len(v) > 1}
        taxonomy_map = sorted(
            taxonomy_map.items(),
            key=lambda x: len({c for c, _ in x[1]}),
            reverse=True,
        )

        # Keep track of the sequences available per chain, keeping the original
        # order of the sequences in the MSA to favor the best matching sequences
        visited = {(c, s) for c, items in taxonomy_map for s in items}
        available = {}
        for c in chain_ids:
            available[c] = deque(
                i for i in range(1, len(msa[c].sequences)) if (c, i) not in visited
            )

        # Create sequence pairs
        is_paired = []
        pairing = []

        # Start with the first sequence for each chain
        is_paired.append({c: 1 for c in chain_ids})
        pairing.append({c: 0 for c in chain_ids})

        # Then add up to 8191 paired rows
        for _, pairs in taxonomy_map:
            # Group occurences by chain_id in case we have multiple
            # sequences from the same chain and same taxonomy
            chain_occurences = {}
            for chain_id, seq_idx in pairs:
                chain_occurences.setdefault(chain_id, []).append(seq_idx)

            # We create as many pairings as the maximum number of occurences
            max_occurences = max(len(v) for v in chain_occurences.values())
            for i in range(max_occurences):
                row_pairing = {}
                row_is_paired = {}

                # Add the chains present in the taxonomy
                for chain_id, seq_idxs in chain_occurences.items():
                    # Roll over the sequence index to maximize diversity
                    idx = i % len(seq_idxs)
                    seq_idx = seq_idxs[idx]

                    # Add the sequence to the pairing
                    row_pairing[chain_id] = seq_idx
                    row_is_paired[chain_id] = 1

                # Add any missing chains
                for chain_id in chain_ids:
                    if chain_id not in row_pairing:
                        row_is_paired[chain_id] = 0
                        if available[chain_id]:
                            # Add the next available sequence
                            row_pairing[chain_id] = available[chain_id].popleft()
                        else:
                            # No more sequences available, we place a gap
                            row_pairing[chain_id] = -1

                pairing.append(row_pairing)
                is_paired.append(row_is_paired)

                # Break if we have enough pairs
                if len(pairing) >= max_pairs:
                    break

            # Break if we have enough pairs
            if len(pairing) >= max_pairs:
                break

        # Now add up to 16384 unpaired rows total
        max_left = max(len(v) for v in available.values())
        for _ in range(min(max_total - len(pairing), max_left)):
            row_pairing = {}
            row_is_paired = {}
            for chain_id in chain_ids:
                row_is_paired[chain_id] = 0
                if available[chain_id]:
                    # Add the next available sequence
                    row_pairing[chain_id] = available[chain_id].popleft()
                else:
                    # No more sequences available, we place a gap
                    row_pairing[chain_id] = -1

            pairing.append(row_pairing)
            is_paired.append(row_is_paired)

            # Break if we have enough sequences
            if len(pairing) >= max_total:
                break

        # Randomly sample a subset of the pairs
        # ensuring the first row is always present
        if random_subset:
            num_seqs = len(pairing)
            if num_seqs > max_seqs:
                indices = random.choice(
                    np.arange(1, num_seqs), size=max_seqs - 1, replace=False
                )  # noqa: NPY002
                pairing = [pairing[0]] + [pairing[i] for i in indices]
                is_paired = [is_paired[0]] + [is_paired[i] for i in indices]
        else:
            # Deterministic downsample to max_seqs
            pairing = pairing[:max_seqs]
            is_paired = is_paired[:max_seqs]

        # Map (chain_id, seq_idx, res_idx) to deletion
        deletions = numba.typed.Dict.empty(
            key_type=numba.types.Tuple(
                [numba.types.int64, numba.types.int64, numba.types.int64]),
            value_type=numba.types.int64
        )
        for chain_id, chain_msa in msa.items():
            chain_deletions = chain_msa.deletions
            for sequence in chain_msa.sequences:
                seq_idx = sequence["seq_idx"]
                del_start = sequence["del_start"]
                del_end = sequence["del_end"]
                seq_deletions = chain_deletions[del_start:del_end]
                for deletion_data in seq_deletions:
                    res_idx = deletion_data["res_idx"]
                    deletion_values = deletion_data["deletion"]
                    deletions[(chain_id, seq_idx, res_idx)] = deletion_values

        # Add all the token MSA data
        msa_data, del_data, paired_data = prepare_msa_arrays(
            data.tokens, pairing, is_paired, deletions, msa
        )

        msa_data = torch.tensor(msa_data, dtype=torch.long)
        del_data = torch.tensor(del_data, dtype=torch.float)
        paired_data = torch.tensor(paired_data, dtype=torch.float)

        return msa_data, del_data, paired_data

    construct_paired_msa.correction_id = CORRECTION_ID
    return construct_paired_msa
