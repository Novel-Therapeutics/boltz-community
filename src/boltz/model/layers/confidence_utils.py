import math

import torch
from torch import nn

from boltz.data import const


def resolved_by_sample(
    resolved_mask: torch.Tensor, batch_size: int, multiplicity: int
) -> torch.Tensor:
    """View shared or flattened resolved masks as (batch, sample, atom)."""
    resolved_mask = resolved_mask.bool()
    if resolved_mask.shape[0] == batch_size:
        return resolved_mask[:, None, :].expand(-1, multiplicity, -1)
    return resolved_mask.reshape(batch_size, multiplicity, -1)


def matched_frame_masks(
    feats: dict[str, torch.Tensor], resolved_mask: torch.Tensor, frames_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return resolved frame rows and owned, resolved center columns."""
    batch_size, multiplicity, num_tokens, _ = frames_idx.shape
    resolved = resolved_by_sample(resolved_mask, batch_size, multiplicity)
    batch = torch.arange(batch_size, device=frames_idx.device)[:, None, None, None]
    sample = torch.arange(multiplicity, device=frames_idx.device)[None, :, None, None]
    atoms = resolved[batch, sample, frames_idx]
    if "atom_backbone_feat" in feats and "modified" in feats:
        # For modified nucleotides the featurizer uses argmax even when an
        # expected atom name is absent, so index zero can be a different atom.
        mol_type = feats["mol_type"]
        is_nucleotide = (mol_type == const.chain_type_ids["DNA"]) | (
            mol_type == const.chain_type_ids["RNA"]
        )
        modified_nucleotide = feats["modified"].bool() & is_nucleotide
        offset = 1 + len(const.protein_backbone_atom_index)
        atom_types = torch.tensor(
            [
                offset + const.nucleic_backbone_atom_index[name]
                for name in ("C1'", "C3'", "C4'")
            ],
            device=frames_idx.device,
        )
        named_atoms = feats["atom_backbone_feat"][batch, frames_idx, atom_types].bool()
        atoms = atoms & (~modified_nucleotide[:, None, :, None] | named_atoms)
    token = torch.arange(num_tokens, device=frames_idx.device)
    owns_center = feats["atom_to_token"][batch[..., 0], frames_idx[..., 1], token].bool()
    return atoms.all(dim=-1) & owns_center, atoms[..., 1] & owns_center


def matched_nonpolymer_frames(
    distances: torch.Tensor, chain_resolved: torch.Tensor
) -> torch.Tensor:
    """Select resolved neighbors while keeping each ligand atom as its own center."""
    center = torch.arange(distances.shape[-1], device=distances.device)[None, :, None]
    distances.masked_fill_(~chain_resolved[:, None, :], torch.inf)
    distances.diagonal(dim1=-2, dim2=-1).fill_(torch.inf)
    neighbors = torch.sort(distances, dim=-1).indices[..., :2]
    usable = chain_resolved[:, :, None] & distances.gather(-1, neighbors).isfinite()
    # A repeated center invalidates an underfilled frame but preserves its column.
    neighbors = torch.where(usable, neighbors, center)
    return torch.cat(
        (neighbors[..., :1], center.expand_as(neighbors[..., :1]), neighbors[..., 1:]),
        dim=-1,
    )


def compute_collinear_mask(v1, v2):
    norm1 = torch.norm(v1, dim=1, keepdim=True)
    norm2 = torch.norm(v2, dim=1, keepdim=True)
    v1 = v1 / (norm1 + 1e-6)
    v2 = v2 / (norm2 + 1e-6)
    mask_angle = torch.abs(torch.sum(v1 * v2, dim=1)) < 0.9063
    mask_overlap1 = norm1.reshape(-1) > 1e-2
    mask_overlap2 = norm2.reshape(-1) > 1e-2
    return mask_angle & mask_overlap1 & mask_overlap2


def compute_frame_pred(
    pred_atom_coords,
    frames_idx_true,
    feats,
    multiplicity,
    resolved_mask=None,
    inference=False,
    *,
    raise_on_assignment_error=False,
):
    with torch.amp.autocast(pred_atom_coords.device.type, enabled=False):
        asym_id_token = feats["asym_id"]
        asym_id_atom = torch.bmm(
            feats["atom_to_token"].float(), asym_id_token.unsqueeze(-1).float()
        ).squeeze(-1)

    B, N, _ = pred_atom_coords.shape
    pred_atom_coords = pred_atom_coords.reshape(B // multiplicity, multiplicity, -1, 3)
    frames_idx_pred = (
        frames_idx_true.clone()
        .repeat_interleave(multiplicity, 0)
        .reshape(B // multiplicity, multiplicity, -1, 3)
    )

    matched_resolved = (
        resolved_by_sample(resolved_mask, B // multiplicity, multiplicity)
        if resolved_mask is not None and not inference
        else None
    )

    # Iterate through the batch and modify the frames for nonpolymers
    for i, pred_atom_coord in enumerate(pred_atom_coords):
        token_idx = 0
        atom_idx = 0
        for id in torch.unique(asym_id_token[i]):
            mask_chain_token = (asym_id_token[i] == id) * feats["token_pad_mask"][i]
            mask_chain_atom = (asym_id_atom[i] == id) * feats["atom_pad_mask"][i]
            num_tokens = int(mask_chain_token.sum().item())
            num_atoms = int(mask_chain_atom.sum().item())
            if (
                feats["mol_type"][i, token_idx] != const.chain_type_ids["NONPOLYMER"]
                or num_atoms < 3
            ):
                token_idx += num_tokens
                atom_idx += num_atoms
                continue
            dist_mat = (
                (
                    pred_atom_coord[:, mask_chain_atom.bool()][:, None, :, :]
                    - pred_atom_coord[:, mask_chain_atom.bool()][:, :, None, :]
                )
                ** 2
            ).sum(-1) ** 0.5
            if matched_resolved is not None:
                chain_resolved = matched_resolved[i, :, mask_chain_atom.bool()]
                frames = matched_nonpolymer_frames(dist_mat, chain_resolved)
            else:
                mask_key = "atom_pad_mask" if inference else "atom_resolved_mask"
                chain_resolved = feats[mask_key][i][mask_chain_atom.bool()]
                resolved_pair = 1 - (
                    chain_resolved[None, :] * chain_resolved[:, None]
                ).to(torch.float32)
                resolved_pair[resolved_pair == 1] = torch.inf
                indices = torch.sort(dist_mat + resolved_pair, axis=2).indices
                frames = torch.cat(
                    [indices[:, :, 1:2], indices[:, :, 0:1], indices[:, :, 2:3]],
                    dim=2,
                )
            frames = frames + atom_idx
            try:
                frames_idx_pred[i, :, token_idx : token_idx + num_atoms, :] = frames
            except Exception as e:
                if raise_on_assignment_error:
                    raise
                print(f"Failed to process {feats['pdb_id']} due to {e}")
            token_idx += num_tokens
            atom_idx += num_atoms

    frames_expanded = pred_atom_coords[
        torch.arange(0, B // multiplicity, 1)[:, None, None, None].to(
            frames_idx_pred.device
        ),
        torch.arange(0, multiplicity, 1)[None, :, None, None].to(
            frames_idx_pred.device
        ),
        frames_idx_pred,
    ].reshape(-1, 3, 3)

    # Compute masks for collinearity / overlap
    mask_collinear_pred = compute_collinear_mask(
        frames_expanded[:, 1] - frames_expanded[:, 0],
        frames_expanded[:, 1] - frames_expanded[:, 2],
    ).reshape(B // multiplicity, multiplicity, -1)
    return frames_idx_pred, mask_collinear_pred * feats["token_pad_mask"][:, None, :]


def compute_aggregated_metric(logits, end=1.0):
    # Compute aggregated metric from logits
    num_bins = logits.shape[-1]
    bin_width = end / num_bins
    bounds = torch.arange(
        start=0.5 * bin_width, end=end, step=bin_width, device=logits.device
    )
    probs = nn.functional.softmax(logits, dim=-1)
    plddt = torch.sum(
        probs * bounds.view(*((1,) * len(probs.shape[:-1])), *bounds.shape),
        dim=-1,
    )
    return plddt


def _weighted_mean_or_nan(values, weights, dims):
    """Return a weighted mean, using NaN when the weight sum is zero."""
    weight_sum = weights.sum(dim=dims)
    weighted_sum = (values * weights).sum(dim=dims)
    mean = weighted_sum / torch.clamp(weight_sum, min=1e-10)
    return torch.where(weight_sum > 0, mean, torch.full_like(mean, torch.nan))


def _compute_contact_weight_masks(feats, pred_distogram_logits, multiplicity):
    """Build the contact-weighted masks used for PDE- and PAE-style summaries."""
    pred_distogram_prob = nn.functional.softmax(
        pred_distogram_logits, dim=-1
    ).repeat_interleave(multiplicity, 0)
    contacts = torch.zeros(
        (1, 1, 1, pred_distogram_prob.shape[-1]),
        dtype=pred_distogram_prob.dtype,
        device=pred_distogram_prob.device,
    )
    contacts[:, :, :, : min(20, pred_distogram_prob.shape[-1])] = 1.0
    prob_contact = (pred_distogram_prob * contacts).sum(-1)

    token_pad_mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0).float()
    token_pad_pair_mask = (
        token_pad_mask.unsqueeze(-1)
        * token_pad_mask.unsqueeze(-2)
        * (
            1
            - torch.eye(
                token_pad_mask.shape[1], device=token_pad_mask.device
            ).unsqueeze(0)
        )
    )
    token_pair_mask = token_pad_pair_mask * prob_contact
    asym_id = feats["asym_id"].repeat_interleave(multiplicity, 0)
    token_interface_pair_mask = token_pair_mask * (
        asym_id.unsqueeze(-1) != asym_id.unsqueeze(-2)
    )
    return token_pair_mask, token_interface_pair_mask, asym_id


def compute_pae_summaries(pae, pred_distogram_logits, feats, multiplicity):
    """Compute contact-weighted aggregate PAE summaries."""
    token_pair_mask, token_interface_pair_mask, asym_id = _compute_contact_weight_masks(
        feats, pred_distogram_logits, multiplicity
    )

    complex_pae = _weighted_mean_or_nan(pae, token_pair_mask, dims=(1, 2))
    complex_ipae = _weighted_mean_or_nan(
        pae, token_interface_pair_mask, dims=(1, 2)
    )

    valid_asym_id = asym_id[
        feats["token_pad_mask"].repeat_interleave(multiplicity, 0).bool()
    ]
    asym_ids_list = torch.unique(valid_asym_id).tolist()

    pair_chains_pae = {}
    for idx1 in asym_ids_list:
        chain_pae = {}
        idx1_mask = (asym_id.unsqueeze(-1) == idx1).to(token_pair_mask.dtype)
        for idx2 in asym_ids_list:
            idx2_mask = (asym_id.unsqueeze(-2) == idx2).to(token_pair_mask.dtype)
            chain_pair_mask = token_pair_mask * idx1_mask * idx2_mask
            chain_pae[idx2] = _weighted_mean_or_nan(pae, chain_pair_mask, dims=(1, 2))
        pair_chains_pae[idx1] = chain_pae

    chains_pae = {idx: pair_chains_pae[idx][idx] for idx in asym_ids_list}
    return complex_pae, complex_ipae, chains_pae, pair_chains_pae


def compute_unweighted_pae_summaries(pae, feats, multiplicity, frame_mask=None):
    """Compute unweighted aggregate PAE summaries.

    Plain means over valid token pairs, where ``pae[b, i, j]`` is the expected
    error of token ``j`` after aligning on the frame of token ``i``. Padding and
    the diagonal are excluded, and tokens without a valid frame are excluded on
    the aligned axis, as for pTM / ipTM. This is the averaging used by the
    interface-PAE filters common in binder design (e.g. ``pae_interaction``),
    and matches the definition in upstream Boltz PR #707.

    ``compute_pae_summaries`` instead weights each pair by its predicted contact
    probability, as Boltz does for ``complex_pde`` / ``complex_ipde``.

    Parameters
    ----------
    pae : torch.Tensor
        The aggregated PAE values, shape (B * multiplicity, N, N), in Angstrom.
    feats : Dict[str, torch.Tensor]
        The input features.
    multiplicity : int
        The batch size of the diffusion roll-out.
    frame_mask : torch.Tensor, optional
        Mask of tokens with a valid (non-collinear) frame, shape
        (B * multiplicity, N). If None, only padding is masked.

    Returns
    -------
    Tensor
        complex_pae: mean PAE over all valid off-diagonal pairs, shape (B,).
    Tensor
        complex_ipae: mean PAE over inter-chain pairs, shape (B,); NaN for a
        single chain.
    Dict[int, Tensor]
        chains_pae: mean intra-chain PAE per chain.
    Dict[int, Dict[int, Tensor]]
        pair_chains_pae[c1][c2]: mean PAE of chain ``c2`` tokens aligned on the
        frames of chain ``c1``; NaN when no valid pair exists.

    """
    token_pad_mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0).float()
    asym_id = feats["asym_id"].repeat_interleave(multiplicity, 0)
    if frame_mask is None:
        frame_mask = token_pad_mask
    frame_mask = frame_mask.reshape(-1, frame_mask.shape[-1]).float()

    not_diag = 1 - torch.eye(
        token_pad_mask.shape[1], device=pae.device, dtype=pae.dtype
    ).unsqueeze(0)
    pair_mask = (
        (frame_mask * token_pad_mask).unsqueeze(-1)
        * token_pad_mask.unsqueeze(-2)
        * not_diag
    )
    interface_pair_mask = pair_mask * (asym_id.unsqueeze(-1) != asym_id.unsqueeze(-2))

    complex_pae = _weighted_mean_or_nan(pae, pair_mask, dims=(1, 2))
    complex_ipae = _weighted_mean_or_nan(pae, interface_pair_mask, dims=(1, 2))

    valid_asym_id = asym_id[token_pad_mask.bool()]
    asym_ids_list = torch.unique(valid_asym_id).tolist()

    pair_chains_pae = {}
    for idx1 in asym_ids_list:
        idx1_mask = (asym_id.unsqueeze(-1) == idx1).to(pair_mask.dtype)
        pair_chains_pae[idx1] = {
            idx2: _weighted_mean_or_nan(
                pae,
                pair_mask * idx1_mask * (asym_id.unsqueeze(-2) == idx2).to(pair_mask.dtype),
                dims=(1, 2),
            )
            for idx2 in asym_ids_list
        }

    chains_pae = {idx: pair_chains_pae[idx][idx] for idx in asym_ids_list}
    return complex_pae, complex_ipae, chains_pae, pair_chains_pae


IPSAE_PAE_CUTOFF = 10.0
IPSAE_FIXED_D0 = 2.0

# Atomic numbers of the ions in ipSAE2's ion list (Li, Na, K, Rb, Cs, Mg, Ca, Sr,
# Ba, Mn, Fe, Co, Ni, Cu, Zn, Cd, Al, Ga, Hg, Pb, F, Cl, Br, I)
IPSAE_ION_ELEMENTS = {
    3, 11, 19, 37, 55, 12, 20, 38, 56, 25, 26, 27, 28, 29, 30, 48, 13, 31, 80, 82,
    9, 17, 35, 53,
}

# Lower rank aligns the pair when two molecule types differ
_IPSAE_TYPE_RANK = {"prot": 0, "nuc": 1, "lig": 2, "ion": 3}


def _ipsae_molecules(asym_id, mol_type, residue_index, elements):
    """Classify each chain and give every token the scoring unit it belongs to."""
    types, units = {}, {}
    for chain in torch.unique(asym_id).tolist():
        idx = torch.nonzero(asym_id == chain).flatten()
        kind = mol_type[idx[0]].item()
        if kind == const.chain_type_ids["PROTEIN"]:
            types[chain] = "prot"
        elif kind in (const.chain_type_ids["DNA"], const.chain_type_ids["RNA"]):
            types[chain] = "nuc"
        elif len(idx) == 1 and elements[idx[0]].item() in IPSAE_ION_ELEMENTS:
            types[chain] = "ion"
        else:
            types[chain] = "lig"
        if types[chain] in ("prot", "nuc"):
            # Residues tokenized per atom (for example modified ones) count once
            _, unit = torch.unique(residue_index[idx], return_inverse=True)
        else:
            unit = torch.arange(len(idx))
        units[chain] = (idx, unit)
    return types, units


def _ipsae_direction(pae, aligned, frames, scored, unit, scored_type, pae_cutoff):
    """Best score over the aligned chain's valid frames, or NaN without one."""
    rows = aligned[frames[aligned]]
    if len(rows) == 0:
        return torch.nan
    block = pae[rows][:, scored]
    if scored_type in ("prot", "nuc"):
        passed = torch.isfinite(block) & (block <= pae_cutoff)
    else:
        if not torch.isfinite(block).all():
            msg = "Nonfinite ligand/ion PAE: cannot score the whole molecule"
            raise ValueError(msg)
        passed = torch.ones_like(block, dtype=torch.bool)
    n_units = int(unit.max()) + 1
    hits = torch.zeros(len(rows), n_units, dtype=block.dtype)
    hits.index_add_(1, unit, passed.to(block.dtype))
    n0 = (hits > 0).sum(-1).to(block.dtype)
    if scored_type == "prot":
        d0 = torch.clamp(
            1.24 * torch.sign(torch.clamp(n0, min=1) - 15)
            * torch.abs(torch.clamp(n0, min=1) - 15) ** (1 / 3) - 1.8,
            min=IPSAE_FIXED_D0,
        )
    else:
        d0 = torch.full_like(n0, IPSAE_FIXED_D0)
    tm = torch.where(passed, 1 / (1 + (block / d0.unsqueeze(-1)) ** 2), 0)
    unit_tm = torch.zeros_like(hits).index_add_(1, unit, tm)
    unit_mean = torch.where(hits > 0, unit_tm / torch.clamp(hits, min=1), 0)
    scores = torch.where(n0 > 0, unit_mean.sum(-1) / torch.clamp(n0, min=1), 0)
    return scores.max().item()


def compute_ipsae(pae, feats, multiplicity, frame_mask=None, pae_cutoff=IPSAE_PAE_CUTOFF):
    """Compute directional and final ipSAE for every pair of molecules.

    Follows ipSAE2 (Dunbrack, 2026, bioRxiv 10.64898/2026.11.02.763449) with the
    defaults of its reference implementation, DunbrackLab/IPSAE2 v0.1.13. For
    every valid frame of the aligned molecule, the scored molecule's units give
    a mean of 1 / (1 + (PAE / d0)^2), and the direction takes the best frame.
    Protein residues and nucleotides count when PAE <= ``pae_cutoff``. Ligand
    atoms and ions always count. Nonfinite polymer PAE is excluded, and
    nonfinite PAE for a scored ligand or ion raises ValueError. d0 is 1.24 (n0 - 15)^(1/3) - 1.8 with a 2 A
    floor for a scored protein, and 2 A otherwise. A residue tokenized per atom
    counts once, through the mean of its passing atoms. Ions have no frame.

    The final score takes the larger direction for two molecules of the same
    type, and otherwise aligns on the more complex one (protein, then nucleic
    acid, then ligand, then ion).

    Parameters
    ----------
    pae : torch.Tensor
        The aggregated PAE values, shape (B * multiplicity, N, N), in Angstrom,
        where ``pae[b, i, j]`` is the error of token ``j`` aligned on token ``i``.
    feats : Dict[str, torch.Tensor]
        The input features.
    multiplicity : int
        The batch size of the diffusion roll-out.
    frame_mask : torch.Tensor, optional
        Mask of tokens with a valid frame, shape (B * multiplicity, N). If None,
        every token except ions counts as a valid frame.
    pae_cutoff : float
        PAE threshold in Angstrom for scored protein residues and nucleotides.

    Returns
    -------
    Dict[int, Dict[int, Tensor]]
        pair_chains_ipsae[c1][c2]: final ipSAE of the pair, symmetric, shape
        (B * multiplicity,). NaN on the diagonal, between two ions and when the
        chosen direction has no valid frame.
    Dict[int, Dict[int, Tensor]]
        pair_chains_ipsae_directional[c1][c2]: ipSAE of chain ``c2`` scored on
        the frames of chain ``c1``. NaN on the diagonal and without a valid frame.

    """
    asym_id = feats["asym_id"].repeat_interleave(multiplicity, 0).cpu()
    pad = feats["token_pad_mask"].repeat_interleave(multiplicity, 0).bool().cpu()
    mol_type = feats["mol_type"].repeat_interleave(multiplicity, 0).cpu()
    residue_index = feats["residue_index"].repeat_interleave(multiplicity, 0).cpu()
    elements = torch.bmm(
        feats["token_to_rep_atom"].float(), feats["ref_element"].float()
    ).argmax(-1).repeat_interleave(multiplicity, 0).cpu()
    if frame_mask is None:
        frame_mask = pad
    frame_mask = frame_mask.reshape(pad.shape).bool().cpu() & pad
    # MPS has no float64, so the move to the CPU comes first
    pae = pae.detach().cpu().double()

    chains = torch.unique(asym_id[pad]).tolist()
    final = {c1: {c2: [] for c2 in chains} for c1 in chains}
    directional = {c1: {c2: [] for c2 in chains} for c1 in chains}
    for b in range(pae.shape[0]):
        types, units = _ipsae_molecules(
            asym_id[b][pad[b]], mol_type[b][pad[b]], residue_index[b][pad[b]],
            elements[b][pad[b]],
        )
        sample_pae = pae[b][pad[b]][:, pad[b]]
        frames = frame_mask[b][pad[b]].clone()
        for chain, kind in types.items():
            if kind == "ion":
                frames[units[chain][0]] = False
        for c1 in chains:
            for c2 in chains:
                value = torch.nan
                if c1 != c2 and c1 in types and c2 in types:
                    (aligned, _), (scored, unit) = units[c1], units[c2]
                    value = _ipsae_direction(
                        sample_pae, aligned, frames, scored, unit, types[c2], pae_cutoff
                    )
                directional[c1][c2].append(value)
        for c1 in chains:
            for c2 in chains:
                d12, d21 = directional[c1][c2][-1], directional[c2][c1][-1]
                value = torch.nan
                if c1 != c2 and c1 in types and c2 in types and not (
                    types[c1] == types[c2] == "ion"
                ):
                    rank1, rank2 = _IPSAE_TYPE_RANK[types[c1]], _IPSAE_TYPE_RANK[types[c2]]
                    if rank1 == rank2:
                        defined = [v for v in (d12, d21) if not math.isnan(v)]
                        value = max(defined) if defined else torch.nan
                    else:
                        value = d12 if rank1 < rank2 else d21
                final[c1][c2].append(value)

    def to_tensors(table):
        return {
            c1: {c2: torch.tensor(v, dtype=torch.float32, device=feats["asym_id"].device)
                 for c2, v in row.items()}
            for c1, row in table.items()
        }

    return to_tensors(final), to_tensors(directional)


def tm_function(d, Nres):
    d0 = 1.24 * (torch.clip(Nres, min=19) - 15) ** (1 / 3) - 1.8
    return 1 / (1 + (d / d0) ** 2)


def compute_ptms(logits, x_preds, feats, multiplicity, frame_mask=None):
    # It needs to take as input the mask of the frames as they are not used to compute the PTM
    if frame_mask is None:
        _, frame_mask = compute_frame_pred(
            x_preds, feats["frames_idx"], feats, multiplicity, inference=True
        )
    mask_collinear_pred = frame_mask
    # mask overlapping, collinear tokens and ions (invalid frames)
    mask_pad = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
    maski = mask_collinear_pred.reshape(-1, mask_collinear_pred.shape[-1])
    pair_mask_ptm = maski[:, :, None] * mask_pad[:, None, :] * mask_pad[:, :, None]
    asym_id = feats["asym_id"].repeat_interleave(multiplicity, 0)
    pair_mask_iptm = (
        maski[:, :, None]
        * (asym_id[:, None, :] != asym_id[:, :, None])
        * mask_pad[:, None, :]
        * mask_pad[:, :, None]
    )
    num_bins = logits.shape[-1]
    bin_width = 32.0 / num_bins
    end = 32.0
    pae_value = torch.arange(
        start=0.5 * bin_width, end=end, step=bin_width, device=logits.device
    ).unsqueeze(0)
    N_res = mask_pad.sum(dim=-1, keepdim=True)
    tm_value = tm_function(pae_value, N_res).unsqueeze(1).unsqueeze(2)
    probs = nn.functional.softmax(logits, dim=-1)
    tm_expected_value = torch.sum(
        probs * tm_value,
        dim=-1,
    )  # shape (B, N, N)
    ptm = torch.max(
        torch.sum(tm_expected_value * pair_mask_ptm, dim=-1)
        / (torch.sum(pair_mask_ptm, dim=-1) + 1e-5),
        dim=1,
    ).values
    iptm = torch.max(
        torch.sum(tm_expected_value * pair_mask_iptm, dim=-1)
        / (torch.sum(pair_mask_iptm, dim=-1) + 1e-5),
        dim=1,
    ).values

    # compute ligand and protein iPTM
    token_type = feats["mol_type"]
    token_type = token_type.repeat_interleave(multiplicity, 0)
    is_ligand_token = (token_type == const.chain_type_ids["NONPOLYMER"]).float()
    is_protein_token = (token_type == const.chain_type_ids["PROTEIN"]).float()

    ligand_iptm_mask = (
        maski[:, :, None]
        * (asym_id[:, None, :] != asym_id[:, :, None])
        * mask_pad[:, None, :]
        * mask_pad[:, :, None]
        * (
            (is_ligand_token[:, :, None] * is_protein_token[:, None, :])
            + (is_protein_token[:, :, None] * is_ligand_token[:, None, :])
        )
    )
    protein_ipmt_mask = (
        maski[:, :, None]
        * (asym_id[:, None, :] != asym_id[:, :, None])
        * mask_pad[:, None, :]
        * mask_pad[:, :, None]
        * (is_protein_token[:, :, None] * is_protein_token[:, None, :])
    )

    ligand_iptm = torch.max(
        torch.sum(tm_expected_value * ligand_iptm_mask, dim=-1)
        / (torch.sum(ligand_iptm_mask, dim=-1) + 1e-5),
        dim=1,
    ).values
    protein_iptm = torch.max(
        torch.sum(tm_expected_value * protein_ipmt_mask, dim=-1)
        / (torch.sum(protein_ipmt_mask, dim=-1) + 1e-5),
        dim=1,
    ).values

    # Compute pair chain ipTM
    chain_pair_iptm = {}
    asym_ids_list = torch.unique(asym_id).tolist()
    for idx1 in asym_ids_list:
        chain_iptm = {}
        for idx2 in asym_ids_list:
            mask_pair_chain = (
                maski[:, :, None]
                * (asym_id[:, None, :] == idx1)
                * (asym_id[:, :, None] == idx2)
                * mask_pad[:, None, :]
                * mask_pad[:, :, None]
            )

            chain_iptm[idx2] = torch.max(
                torch.sum(tm_expected_value * mask_pair_chain, dim=-1)
                / (torch.sum(mask_pair_chain, dim=-1) + 1e-5),
                dim=1,
            ).values
        chain_pair_iptm[idx1] = chain_iptm

    return ptm, iptm, ligand_iptm, protein_iptm, chain_pair_iptm
