"""Synthetic PAE targets, masks and reductions."""

import itertools

import pytest
import torch

from boltz.data import const
from boltz.model.layers.confidence_utils import compute_frame_pred as frame_v2
from boltz.model.loss.confidence import compute_frame_pred as frame_v1
from boltz.model.loss.confidence import pae_loss as pae_loss_v1
from boltz.model.loss.confidencev2 import get_target_pae
from boltz.model.loss.confidencev2 import pae_loss as pae_loss_v2
from boltz.model.loss.validation import compute_pae_mae

PROTEIN = const.chain_type_ids["PROTEIN"]
DNA = const.chain_type_ids["DNA"]
RNA = const.chain_type_ids["RNA"]
LIGAND = const.chain_type_ids["NONPOLYMER"]


def _case(batch, samples, mapping_dtype=torch.long):
    """Two layouts with distinct chain, modality and per-sample masks."""
    frames = torch.tensor(
        [[i, i + 1, i + 2] for i in range(0, 12, 3)]
        + [[i, i, i] for i in range(12, 16)]
        + [[16, 17, 18]]
    ).repeat(batch, 1, 1)
    frames[:, 2] = 7  # Undefined polymer frame, with a usable center.
    owners = torch.tensor(
        [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3 + list(range(4, 8)) + [8] * 3
    )
    types = torch.tensor(
        [[PROTEIN, PROTEIN, PROTEIN, DNA], [RNA, PROTEIN, PROTEIN, PROTEIN]][:batch]
    )
    chains = torch.tensor([[0, 0, 1, 2], [0, 1, 1, 2]][:batch])
    feats = {
        "frames_idx": frames,
        "atom_to_token": torch.nn.functional.one_hot(owners, 9)
        .to(mapping_dtype)
        .repeat(batch, 1, 1),
        "asym_id": torch.cat(
            [
                chains,
                torch.full((batch, 4), 3),
                torch.zeros(batch, 1, dtype=torch.long),
            ],
            1,
        ),
        "mol_type": torch.cat(
            [types, torch.full((batch, 4), LIGAND), torch.full((batch, 1), PROTEIN)], 1
        ),
        "atom_pad_mask": torch.tensor([1.0] * 16 + [0.0] * 3).repeat(batch, 1),
        "token_pad_mask": torch.tensor([1.0] * 8 + [0.0]).repeat(batch, 1),
        "atom_resolved_mask": torch.ones(batch, 19),
        "frame_resolved_mask": torch.ones(batch, 9),
    }
    feats["atom_resolved_mask"][:, 0] = 0
    feats["frame_resolved_mask"][:, 0] = 0  # Recovered after symmetry matching.
    local = torch.tensor([[-1.0, 0, 0], [0.0, 0, 0], [0.0, 1, 0]])
    coords = torch.cat(
        [local + torch.tensor([2.0 * i, 0.6 * i, 0.4 * i]) for i in range(4)]
        + [torch.tensor([[3.1, 3, 2], [4.4, 3, 2], [3.2, 4.6, 2], [3.4, 3, 4]])]
        + [local + 4]
    )
    true = coords.repeat(batch, samples, 1, 1)
    pred = true.clone()
    resolved = torch.ones(batch, samples, len(owners))
    for b, m in itertools.product(range(batch), range(samples)):
        kind = (b + m) % 5
        if kind == 0:
            resolved[b, m, [3, 12]] = 0  # A missing flank and a ligand center.
        elif kind == 1:
            resolved[b, m, [1, 13, 14]] = 0  # Too few ligand atoms for a frame.
        elif kind == 2:
            true[b, m, 11] = true[b, m, 10] - (true[b, m, 9] - true[b, m, 10])
        elif kind == 3:
            pred[b, m, 13] = pred[b, m, 12]  # Coincident ligand atoms.
        else:
            resolved[b, m] = 0
        true[b, m, :12, 1] += 0.43 * b
        pred[b, m] *= torch.tensor([1.0 + 0.09 * m, 1.24 + 0.13 * b, 1.0])
        pred[b, m, 12:16] += torch.tensor([0.34 * b, 0.2 * m, 1.13])
        if kind == 2:
            pred[b, m, 13, 2] += 1.9
            pred[b, m, 5] = pred[b, m, 4] - (pred[b, m, 3] - pred[b, m, 4])
    return feats, true, pred, resolved


def _reference(feats, true, pred, matched):
    """Loop over samples and tokens to build expected geometry and masks."""
    batch, samples = true.shape[:2]
    tokens = feats["frames_idx"].shape[1]
    targets = torch.zeros(batch, samples, tokens, tokens)
    valid = torch.zeros_like(targets, dtype=torch.bool)

    def token_frame(b, t, xyz, resolved):
        atom_ids = feats["atom_to_token"][b, :, t].nonzero().flatten().tolist()
        a, center, c = feats["frames_idx"][b, t].tolist()
        if feats["mol_type"][b, t] == LIGAND:
            (center,) = atom_ids
            same_chain = feats["asym_id"][b] == feats["asym_id"][b, t]
            chain_atoms = feats["atom_to_token"][b, :, same_chain].any(-1)
            neighbors = sorted(
                (
                    j
                    for j in range(len(xyz))
                    if j != center and chain_atoms[j] and resolved[j]
                ),
                key=lambda j: float((xyz[j] - xyz[center]).norm()),
            )
            a, c = (neighbors + [center, center])[:2]
        center_ok = center in atom_ids and bool(resolved[center])
        if not center_ok or not (resolved[a] and resolved[c]):
            return center, center_ok, None
        u, v = xyz[a] - xyz[center], xyz[c] - xyz[center]
        nu, nv = float(u.norm()), float(v.norm())
        if min(nu, nv) <= 0.01 or abs(float(u @ v) / (nu * nv)) >= 0.9063:
            return center, center_ok, None
        u, v = u / (nu + 1e-5), v / (nv + 1e-5)
        bisector, difference = u + v, v - u
        x = bisector / (bisector.norm() + 1e-5)
        y = difference / (difference.norm() + 1e-5)
        return center, center_ok, torch.stack((x, y, torch.linalg.cross(x, y)))

    for b, m in itertools.product(range(batch), range(samples)):
        resolved = matched[b, m]
        actual, predicted = true[b, m], pred[b, m]
        true_frames = [token_frame(b, t, actual, resolved) for t in range(tokens)]
        pred_frames = [token_frame(b, t, predicted, resolved) for t in range(tokens)]
        for row, col in itertools.product(range(tokens), repeat=2):
            i, _, true_basis = true_frames[row]
            j, center_ok, _ = true_frames[col]
            pi, _, pred_basis = pred_frames[row]
            pj, _, _ = pred_frames[col]
            if (
                not (
                    feats["token_pad_mask"][b, row] and feats["token_pad_mask"][b, col]
                )
                or not center_ok
                or true_basis is None
                or pred_basis is None
            ):
                continue
            valid[b, m, row, col] = True
            delta = true_basis @ (actual[j] - actual[i]) - pred_basis @ (
                predicted[pj] - predicted[pi]
            )
            targets[b, m, row, col] = (delta.square().sum() + 1e-8).sqrt()
    return targets, valid


def _modality(feats, b, i, j):
    left, right = feats["mol_type"][b, [i, j]].tolist()
    if left == right == PROTEIN:
        if feats["asym_id"][b, i] == feats["asym_id"][b, j]:
            return "intra_protein"
        return "protein_protein"
    return {
        (DNA, PROTEIN): "dna_protein",
        (RNA, PROTEIN): "rna_protein",
        (LIGAND, PROTEIN): "ligand_protein",
        (DNA, LIGAND): "dna_ligand",
        (RNA, LIGAND): "rna_ligand",
        (LIGAND, LIGAND): "intra_ligand",
        (DNA, DNA): "intra_dna",
        (RNA, RNA): "intra_rna",
    }.get((left, right))


@pytest.mark.parametrize(
    ("batch", "samples", "shared"),
    [(2, 2, False), (2, 1, False), (1, 1, False), (1, 5, False), (2, 2, True)],
)
def test_validation_pae_pairs_stay_with_their_example_and_sample(
    batch, samples, shared
):
    feats, true, pred, resolved = _case(batch, samples)
    if shared:
        resolved = resolved[:, :1].expand_as(resolved)
    targets, valid = _reference(feats, true, pred, resolved)
    predicted_pae = (
        torch.arange(targets.numel(), dtype=torch.float).reshape_as(targets) * 0.031
    )
    modalities = (
        "dna_protein",
        "rna_protein",
        "ligand_protein",
        "dna_ligand",
        "rna_ligand",
        "intra_ligand",
        "intra_dna",
        "intra_rna",
        "intra_protein",
        "protein_protein",
    )
    errors = {modality: [] for modality in modalities}
    for b, m, i, j in valid.nonzero().tolist():
        key = _modality(feats, b, i, j) or _modality(feats, b, j, i)
        target = min(int(2 * targets[b, m, i, j]), 63) * 0.5 + 0.25
        errors[key].append(abs(target - float(predicted_pae[b, m, i, j])))

    mae, counts = compute_pae_mae(
        pred_atom_coords=pred.flatten(0, 1),
        feats=feats,
        true_atom_coords=true.flatten(0, 1),
        pred_pae=predicted_pae.flatten(0, 1),
        true_coords_resolved_mask=resolved[:, 0] if shared else resolved.flatten(0, 1),
        multiplicity=samples,
    )
    assert mae.keys() == counts.keys() == errors.keys()
    for key, values in errors.items():
        assert counts[key].item() == len(values), key
        assert mae[key].item() == pytest.approx(sum(values) / (len(values) + 1e-5)), key


def test_validation_pae_single_sample_does_not_duplicate_pair_counts():
    feats, _, _, _ = _case(2, 1)
    feats["mol_type"] = torch.tensor([[PROTEIN], [DNA]])
    for key in ("frames_idx", "asym_id", "token_pad_mask", "frame_resolved_mask"):
        feats[key] = feats[key][:, :1]
    for key in ("atom_pad_mask", "atom_resolved_mask"):
        feats[key] = torch.ones(2, 3)
    feats["atom_to_token"] = torch.ones(2, 3, 1, dtype=torch.long)
    feats["frame_resolved_mask"] = torch.ones(2, 1)
    coords = torch.tensor([[1.0, 0, 0], [0, 0, 0], [0, 1.0, 0]]).expand(2, -1, -1)
    mae, counts = compute_pae_mae(
        coords, feats, coords, torch.tensor([[[0.25]], [[5.25]]]), torch.ones(2, 3)
    )
    assert counts["intra_protein"].item() == counts["intra_dna"].item() == 1
    assert mae["intra_protein"].item() == 0
    assert mae["intra_dna"].item() == pytest.approx(5 / (1 + 1e-5))


@pytest.mark.parametrize("build_frames", [frame_v1, frame_v2])
def test_legacy_ligand_frames_match_pinned_no_mask_and_inference(build_frames):
    feats, _, pred, _ = _case(1, 2)
    feats["atom_resolved_mask"][0, 12] = 0
    pred = pred.flatten(0, 1)
    expected_mask = torch.tensor(
        [True, True, False, True, True, True, True, True, False]
    )
    expected_ligand_frames = {
        False: [[13, 12, 14], [15, 13, 14], [13, 14, 15], [13, 15, 14]],
        True: [[13, 12, 14], [12, 13, 15], [12, 14, 13], [12, 15, 13]],
    }
    for inference, ligand_frames in expected_ligand_frames.items():
        frames, mask = build_frames(
            pred,
            feats["frames_idx"],
            feats,
            2,
            inference=inference,
            resolved_mask=torch.zeros(2, 19) if inference else None,
        )
        expected = feats["frames_idx"].clone()
        expected[0, 4:8] = torch.tensor(ligand_frames)
        torch.testing.assert_close(frames, expected[:, None].expand_as(frames))
        torch.testing.assert_close(mask.bool(), expected_mask.expand_as(mask))

    # A shared all-resolved mask gives the same frames as inference here.
    frames_all, mask_all = build_frames(
        pred, feats["frames_idx"], feats, 2, resolved_mask=torch.ones(1, 19)
    )
    torch.testing.assert_close(frames_all, frames)
    torch.testing.assert_close(mask_all, mask)


@pytest.mark.parametrize("build_frames", [frame_v1, frame_v2])
def test_matched_ligand_keeps_its_center_even_on_ties_and_underfilled_frames(
    build_frames,
):
    feats, _, pred, resolved = _case(1, 5)
    frames, geometry_ok = build_frames(
        pred.flatten(0, 1), feats["frames_idx"], feats, 5, resolved.flatten(0, 1)
    )
    torch.testing.assert_close(frames[0, :, 4:8, 1], torch.arange(12, 16).expand(5, -1))
    # Fewer than three resolved ligand atoms, or none at all.
    assert not geometry_ok[0, [1, 4], 4:8].any()
    # Two atoms share coordinates in sample 3, so both own centers overlap a neighbor.
    assert not geometry_ok[0, 3, 4:6].any()


def _logits(shape):
    positions = torch.arange(torch.Size(shape).numel(), dtype=torch.float)
    return (positions.sin() + (positions / 13).cos()).reshape(shape).requires_grad_()


def _mean_error(logits, labels):
    if labels.numel() == 0:
        return logits.new_zeros(())
    return torch.nn.functional.cross_entropy(logits, labels, reduction="sum") / (
        labels.numel() + 1e-7
    )


def _expected_absolute(logits, target, valid, max_dist, keep_records):
    samples = logits.shape[1]
    bins = logits.shape[-1]
    losses = []
    for b, m in itertools.product(keep_records, range(samples)):
        keep = valid[b, m]
        values = target[b, m][keep]
        labels = (values * (bins / max_dist)).long().clamp(max=bins - 1)
        losses.append(_mean_error(logits[b, m][keep], labels))
    return torch.stack(losses).mean()


@pytest.mark.parametrize(
    ("mapping_dtype", "shared"),
    [(torch.long, False), (torch.bool, False), (torch.float, True)],
)
def test_confidence_pae_targets_losses_and_gradients(mapping_dtype, shared):
    batch, samples = 2, 5
    feats, true, pred, resolved = _case(batch, samples, mapping_dtype)
    # A noncollinear frame referencing another token cannot supply a row or column.
    feats["frames_idx"][1, 2] = feats["frames_idx"][1, 1]
    if shared:
        resolved = resolved[:, :1].expand_as(resolved)
    target, valid = _reference(feats, true, pred, resolved)
    inputs = {
        "pred_atom_coords": pred.flatten(0, 1),
        "feats": feats,
        "true_atom_coords": true.flatten(0, 1),
        "true_coords_resolved_mask": resolved[:, 0]
        if shared
        else resolved.flatten(0, 1),
        "multiplicity": samples,
    }
    actual_target, actual_mask = get_target_pae(**inputs)
    torch.testing.assert_close(actual_mask.bool(), valid)
    torch.testing.assert_close(
        actual_target[valid], target[valid], atol=2e-6, rtol=1e-5
    )

    logits = _logits((*target.shape, 8))
    max_dist = 2.0
    expected = _expected_absolute(logits, target, valid, max_dist, range(batch))
    (expected_grad,) = torch.autograd.grad(expected, logits)

    loss_v1 = pae_loss_v1(logits.flatten(0, 1), **inputs, max_dist=max_dist)
    loss_v2, _ = pae_loss_v2(logits.flatten(0, 1), **inputs, max_dist=max_dist)
    for loss in (loss_v1, loss_v2):
        torch.testing.assert_close(loss, expected)
        (grad,) = torch.autograd.grad(loss, logits)
        torch.testing.assert_close(grad, expected_grad)


@pytest.mark.parametrize("mask_record", [False, True])
def test_relative_pae_requires_both_samples_to_have_the_pair(mask_record):
    batch, samples, bins = 2, 5, 8
    feats, true, pred, resolved = _case(batch, samples)
    target, valid = _reference(feats, true, pred, resolved)
    assert (valid[0, 0] & ~valid[0, 1]).any()
    assert (valid[0, 0] & valid[0, 1]).any()
    assert not (valid[0, 0] & valid[0, 4]).any()
    max_dist = 2.0
    logits = _logits((*target.shape, bins))
    relative_logits = _logits(
        (batch, samples, samples, *target.shape[-2:], 2 * bins - 1)
    )
    keep_records = [0] if mask_record else [0, 1]
    expected_relative = []
    for b, i, j in itertools.product(keep_records, range(samples), range(samples)):
        keep = valid[b, i] & valid[b, j]
        delta = target[b, i][keep] - target[b, j][keep]
        labels = (delta * (bins / max_dist)).long().clamp(1 - bins, bins - 1) + bins - 1
        expected_relative.append(_mean_error(relative_logits[b, i, j][keep], labels))
    expected_relative = torch.stack(expected_relative).mean()
    expected_absolute = _expected_absolute(
        logits, target, valid, max_dist, keep_records
    )

    abs_loss, rel_loss = pae_loss_v2(
        logits.flatten(0, 1),
        pred.flatten(0, 1),
        feats,
        true.flatten(0, 1),
        resolved.flatten(0, 1),
        multiplicity=samples,
        max_dist=max_dist,
        mask_loss=torch.tensor([1.0, 0.0]) if mask_record else None,
        relative_confidence_supervision=True,
        relative_pred_pae=relative_logits,
    )
    torch.testing.assert_close(abs_loss, expected_absolute)
    torch.testing.assert_close(rel_loss, expected_relative)
    grads = torch.autograd.grad(abs_loss + rel_loss, (logits, relative_logits))
    expected_grads = torch.autograd.grad(
        expected_absolute + expected_relative, (logits, relative_logits)
    )
    torch.testing.assert_close(grads, expected_grads)


@pytest.mark.parametrize("missing", [None, "flank", "center"])
def test_modified_nucleotide_argmax_fallback_cannot_supply_a_missing_atom(missing):
    feats, true, pred, resolved = _case(1, 1)
    feats["modified"] = torch.zeros_like(feats["mol_type"])
    feats["modified"][0, 2:4] = 1
    feats["frame_resolved_mask"][0, 2:4] = 0
    features = torch.zeros(1, true.shape[-2], 17, dtype=torch.long)
    # The modified protein has a repeated frame placeholder and a resolved CA center.
    features[0, 6:9, 1:4] = torch.eye(3, dtype=features.dtype)  # N, CA, C
    # Channels follow the featurizer's atom-name encoding: P, C4', C3', C1'.
    p, c4, c3, c1 = 5, 10, 12, 16
    feats["atom_backbone_feat"] = features
    a, b, c = (9, 10, 11)
    if missing == "center":
        feats["frames_idx"][0, 3] = torch.tensor([b, a, c])
        features[0, a, p] = features[0, b, c1] = 1
    else:
        features[0, a, p if missing == "flank" else c1] = features[0, b, c3] = 1
    features[0, c, c4] = 1
    _, valid = _reference(feats, true, pred, resolved)
    if missing is not None:
        valid[:, :, 3, :] = False
    if missing == "center":
        valid[:, :, :, 3] = False
    assert not valid[:, :, 2, :].any()
    assert valid[:, :, :, 2].any()
    _, mask = get_target_pae(
        pred.flatten(0, 1), feats, true.flatten(0, 1), resolved.flatten(0, 1)
    )
    torch.testing.assert_close(mask.bool(), valid)
