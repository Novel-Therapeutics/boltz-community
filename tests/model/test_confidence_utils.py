import math
from itertools import combinations

import pytest
import torch

from boltz.data import const
from boltz.model.layers.confidence_utils import (
    compute_frame_pred,
    compute_ipsae,
    compute_pae_summaries,
    compute_ptms,
    compute_unweighted_pae_summaries,
)


def test_compute_pae_summaries_are_contact_weighted_and_nan_when_undefined():
    pae = torch.tensor(
        [
            [
                [0.0, 2.0, 4.0, 20.0],
                [6.0, 0.0, 8.0, 22.0],
                [10.0, 12.0, 0.0, 24.0],
                [26.0, 28.0, 30.0, 0.0],
            ]
        ]
    )
    asym_id = torch.tensor([[0, 0, 1, 1]])
    token_pad_mask = torch.tensor([[True, True, True, False]])

    pred_distogram_logits = torch.full((1, 4, 4, 64), -20.0)
    pred_distogram_logits[..., 20] = 20.0
    for i, j in [(0, 1), (1, 0), (0, 2), (2, 0)]:
        pred_distogram_logits[0, i, j, 20] = -20.0
        pred_distogram_logits[0, i, j, 0] = 20.0

    feats = {
        "asym_id": asym_id,
        "token_pad_mask": token_pad_mask,
    }

    complex_pae, complex_ipae, chains_pae, pair_chains_pae = compute_pae_summaries(
        pae, pred_distogram_logits, feats, multiplicity=1
    )

    assert torch.allclose(complex_pae, torch.tensor([5.5]))
    assert torch.allclose(complex_ipae, torch.tensor([7.0]))
    assert torch.allclose(chains_pae[0], torch.tensor([4.0]))
    assert math.isnan(chains_pae[1].item())
    assert torch.allclose(pair_chains_pae[0][0], torch.tensor([4.0]))
    assert torch.allclose(pair_chains_pae[0][1], torch.tensor([4.0]))
    assert torch.allclose(pair_chains_pae[1][0], torch.tensor([10.0]))
    assert math.isnan(pair_chains_pae[1][1].item())


# --- Unweighted PAE summaries -------------------------------------------------
# Hand-computed cases ported from upstream Boltz PR #707 by @AtharvaTilewale
# (https://github.com/jwohlwend/boltz/pull/707), which defines these values,
# so the *_unweighted fields stay comparable with upstream.

def _feats(asym_ids, pad_mask=None):
    asym_id = torch.tensor([asym_ids])
    if pad_mask is None:
        pad_mask = torch.ones_like(asym_id)
    else:
        pad_mask = torch.tensor([pad_mask])
    return {"asym_id": asym_id, "token_pad_mask": pad_mask}


def _block_pae(asym_ids, values):
    """PAE matrix whose value depends only on the (aligned, scored) chain pair."""
    n = len(asym_ids)
    pae = torch.zeros(1, n, n)
    for i in range(n):
        for j in range(n):
            pae[0, i, j] = values[(asym_ids[i], asym_ids[j])]
    return pae


def test_unweighted_two_chain_block_means():
    asym = [0, 0, 0, 1, 1]
    values = {(0, 0): 1.0, (0, 1): 8.0, (1, 0): 6.0, (1, 1): 2.0}
    complex_pae, complex_ipae, chains, pair = compute_unweighted_pae_summaries(
        _block_pae(asym, values), _feats(asym), 1
    )
    # Off-diagonal pairs: 3*2 intra chain 0, 2*1 intra chain 1, 6 + 6 inter.
    expected_complex = (6 * 1.0 + 2 * 2.0 + 6 * 8.0 + 6 * 6.0) / 20
    assert complex_pae.shape == (1,)
    assert torch.isclose(complex_pae[0], torch.tensor(expected_complex))
    assert torch.isclose(complex_ipae[0], torch.tensor((6 * 8.0 + 6 * 6.0) / 12))
    assert torch.isclose(pair[0][0][0], torch.tensor(1.0))
    assert torch.isclose(pair[0][1][0], torch.tensor(8.0))
    assert torch.isclose(pair[1][0][0], torch.tensor(6.0))
    assert torch.isclose(pair[1][1][0], torch.tensor(2.0))
    assert torch.equal(chains[0], pair[0][0])
    assert torch.equal(chains[1], pair[1][1])


def test_unweighted_diagonal_excluded():
    pae = torch.tensor([[[100.0, 3.0], [5.0, 100.0]]])
    complex_pae, _, chains, _ = compute_unweighted_pae_summaries(pae, _feats([0, 0]), 1)
    assert torch.isclose(complex_pae[0], torch.tensor(4.0))
    assert torch.isclose(chains[0][0], torch.tensor(4.0))


def test_unweighted_single_chain_interface_is_nan():
    pae = torch.full((1, 3, 3), 2.0)
    complex_pae, complex_ipae, chains, pair = compute_unweighted_pae_summaries(
        pae, _feats([0, 0, 0]), 1
    )
    assert torch.isclose(complex_pae[0], torch.tensor(2.0))
    assert torch.isnan(complex_ipae[0])
    assert list(pair) == [0]
    assert list(chains) == [0]


def test_unweighted_padding_and_frame_mask():
    asym = [0, 0, 1, 1]
    pad = [1, 1, 1, 0]  # last token is padding
    values = {(0, 0): 1.0, (0, 1): 4.0, (1, 0): 9.0, (1, 1): 2.0}
    pae = _block_pae(asym, values)
    feats = _feats(asym, pad)

    _, complex_ipae, _, pair = compute_unweighted_pae_summaries(pae, feats, 1)
    # Valid inter-chain pairs: (0,2), (1,2) -> 4.0 ; (2,0), (2,1) -> 9.0
    assert torch.isclose(complex_ipae[0], torch.tensor((2 * 4.0 + 2 * 9.0) / 4))
    # Chain 1 has a single valid token -> no intra-chain pair.
    assert torch.isnan(pair[1][1][0])

    # Masking the frame of token 2 removes every row aligned on chain 1.
    frame_mask = torch.tensor([[1, 1, 0, 1]])
    _, complex_ipae, _, pair = compute_unweighted_pae_summaries(
        pae, feats, 1, frame_mask=frame_mask
    )
    assert torch.isclose(complex_ipae[0], torch.tensor(4.0))
    assert torch.isnan(pair[1][0][0])
    assert torch.isclose(pair[0][1][0], torch.tensor(4.0))


def test_unweighted_multiplicity_batches_are_independent():
    pae = torch.stack(
        [
            torch.tensor([[0.0, 2.0], [4.0, 0.0]]),
            torch.tensor([[0.0, 10.0], [20.0, 0.0]]),
        ]
    )
    complex_pae, complex_ipae, _, pair = compute_unweighted_pae_summaries(
        pae, _feats([0, 1]), 2
    )
    assert complex_pae.shape == (2,)
    assert torch.allclose(complex_pae, torch.tensor([3.0, 15.0]))
    assert torch.allclose(complex_ipae, torch.tensor([3.0, 15.0]))
    assert torch.allclose(pair[0][1], torch.tensor([2.0, 10.0]))
    assert torch.allclose(pair[1][0], torch.tensor([4.0, 20.0]))


def test_unweighted_full_frame_mask_matches_plain_off_diagonal_mean():
    pae = torch.rand(1, 3, 3) * 30
    feats = _feats([0, 0, 1])
    a, _, _, _ = compute_unweighted_pae_summaries(pae, feats, 1)
    b, _, _, _ = compute_unweighted_pae_summaries(pae, feats, 1, frame_mask=torch.ones(1, 3))
    off_diag = pae[0][~torch.eye(3, dtype=torch.bool)]
    assert torch.isclose(a[0], off_diag.mean())
    assert torch.isclose(a[0], b[0])
    assert not math.isnan(a[0].item())


def test_contact_weighted_equals_unweighted_when_contact_probability_is_uniform():
    """The two families differ only in the contact weighting.

    With the same contact probability on every pair and no frame mask, the
    weights cancel and both must give identical values.
    """
    torch.manual_seed(0)
    asym = [0, 0, 1, 1, 2]
    pae = torch.rand(1, 5, 5) * 30
    feats = _feats(asym, [1, 1, 1, 1, 0])
    uniform_logits = torch.zeros(1, 5, 5, 64)  # equal bins -> equal contact prob

    weighted = compute_pae_summaries(pae, uniform_logits, feats, multiplicity=1)
    unweighted = compute_unweighted_pae_summaries(pae, feats, 1)

    assert torch.allclose(weighted[0], unweighted[0])
    assert torch.allclose(weighted[1], unweighted[1])
    assert set(weighted[3]) == set(unweighted[3])
    for c1 in weighted[3]:
        for c2 in weighted[3][c1]:
            assert torch.allclose(
                weighted[3][c1][c2], unweighted[3][c1][c2], equal_nan=True
            )


def test_contact_weighting_changes_the_values_when_contacts_vary():
    """Guard the converse: non-uniform contacts must move the weighted values."""
    asym = [0, 0, 1, 1]
    pae = torch.tensor(
        [[[0.0, 2.0, 4.0, 20.0], [6.0, 0.0, 8.0, 22.0],
          [10.0, 12.0, 0.0, 24.0], [26.0, 28.0, 30.0, 0.0]]]
    )
    logits = torch.full((1, 4, 4, 64), -20.0)
    logits[..., 20] = 20.0  # no contact
    logits[0, 0, 2, 20] = -20.0
    logits[0, 0, 2, 0] = 20.0  # only (0, 2) in contact
    weighted_ipae = compute_pae_summaries(pae, logits, _feats(asym), 1)[1]
    unweighted_ipae = compute_unweighted_pae_summaries(pae, _feats(asym), 1)[1]
    assert torch.isclose(weighted_ipae[0], torch.tensor(4.0), atol=1e-3)
    assert torch.isclose(unweighted_ipae[0], torch.tensor((4 + 20 + 8 + 22 + 10 + 12 + 26 + 28) / 8))


@pytest.mark.parametrize("seed", [0, 1])
def test_compute_ptms_accepts_precomputed_frame_mask(seed):
    """Passing the frame mask must give the same result as recomputing it."""
    torch.manual_seed(seed)
    n_tokens, n_atoms = 6, 18  # 3 atoms per token, two protein chains
    feats = {
        "asym_id": torch.tensor([[0, 0, 0, 1, 1, 1]]),
        "token_pad_mask": torch.ones(1, n_tokens),
        "atom_pad_mask": torch.ones(1, n_atoms),
        "mol_type": torch.zeros(1, n_tokens, dtype=torch.long),
        "atom_to_token": torch.repeat_interleave(torch.eye(n_tokens), 3, dim=0)[None],
        "frames_idx": torch.arange(n_atoms).reshape(1, n_tokens, 3),
    }
    coords = torch.randn(1, n_atoms, 3)
    logits = torch.randn(1, n_tokens, n_tokens, 64)

    _, frame_mask = compute_frame_pred(
        coords, feats["frames_idx"], feats, 1, inference=True
    )
    ref = compute_ptms(logits, coords, feats, 1)
    out = compute_ptms(logits, coords, feats, 1, frame_mask=frame_mask)
    for a, b in zip(ref[:4], out[:4]):
        assert torch.allclose(a, b)
    for c1 in ref[4]:
        for c2 in ref[4][c1]:
            assert torch.allclose(ref[4][c1][c2], out[4][c1][c2])


# --- ipSAE ----------------------------------------------------------------------
# The reference below is written from the scoring rules of DunbrackLab/IPSAE2
# v0.1.13, one aligned frame and one scored unit at a time. The protein d0 floor
# follows the --protein-min-d0 default in src/ipsae/cli.py, raised from 1 to 2 A
# in that release. docs/REFERENCE.md still prints the old 1 A floor at that tag.

PROTEIN, DNA, NONPOLYMER = 0, 1, 3
TYPE_RANK = {"prot": 0, "nuc": 1, "lig": 2, "ion": 3}


def _direction_reference(pae, aligned, scored, units, scored_type, frames, cutoff=10.0):
    best = None
    for i in aligned:
        if not frames[i]:
            continue
        per_unit = {}
        for j in scored:
            if scored_type in ("prot", "nuc") and pae[i][j] > cutoff:
                continue
            per_unit.setdefault(units[j], []).append(pae[i][j])
        n0 = len(per_unit)
        if scored_type == "prot":
            x = max(n0, 1) - 15
            d0 = max(2.0, 1.24 * math.copysign(abs(x) ** (1 / 3), x) - 1.8)
        else:
            d0 = 2.0
        score = 0.0
        if n0:
            score = sum(
                sum(1 / (1 + (v / d0) ** 2) for v in values) / len(values)
                for values in per_unit.values()
            ) / n0
        best = score if best is None else max(best, score)
    return math.nan if best is None else best


def _ipsae_reference(pae, chains, types, units, frames):
    names = sorted(set(chains))
    members = {c: [i for i, ci in enumerate(chains) if ci == c] for c in names}
    frames = [f and types[chains[i]] != "ion" for i, f in enumerate(frames)]
    directional = {
        (a, b): _direction_reference(pae, members[a], members[b], units, types[b], frames)
        for a in names for b in names if a != b
    }
    final = {}
    for a in names:
        for b in names:
            if a == b or types[a] == types[b] == "ion":
                continue
            if TYPE_RANK[types[a]] == TYPE_RANK[types[b]]:
                defined = [v for v in (directional[(a, b)], directional[(b, a)]) if not math.isnan(v)]
                final[(a, b)] = max(defined) if defined else math.nan
            elif TYPE_RANK[types[a]] < TYPE_RANK[types[b]]:
                final[(a, b)] = directional[(a, b)]
            else:
                final[(a, b)] = directional[(b, a)]
    return final, directional


def _ipsae_feats(asym_ids, residue_index, mol_type, elements):
    """One atom per token, so every token is its own representative atom."""
    n = len(asym_ids)
    element_one_hot = torch.zeros(1, n, 128)
    for atom, element in enumerate(elements):
        element_one_hot[0, atom, element] = 1.0
    return {
        "asym_id": torch.tensor([asym_ids]),
        "residue_index": torch.tensor([residue_index]),
        "mol_type": torch.tensor([mol_type]),
        "token_pad_mask": torch.ones(1, n, dtype=torch.bool),
        "ref_element": element_one_hot,
        "token_to_rep_atom": torch.eye(n).unsqueeze(0),
    }


def _assert_matches(result, expected):
    for (a, b), value in expected.items():
        got = result[a][b].item()
        if math.isnan(value):
            assert math.isnan(got), (a, b, got)
        else:
            assert got == pytest.approx(value, abs=1e-5), (a, b)


def test_ipsae_protein_pair_matches_reference():
    torch.manual_seed(0)
    chains = [0] * 40 + [1] * 30
    feats = _ipsae_feats(chains, list(range(40)) + list(range(30)), [PROTEIN] * 70, [6] * 70)
    pae = torch.rand(1, 70, 70) * 20
    final, directional = compute_ipsae(pae, feats, multiplicity=1)
    expected_final, expected_directional = _ipsae_reference(
        pae[0].tolist(), chains, {0: "prot", 1: "prot"}, list(range(70)), [True] * 70
    )
    _assert_matches(directional, expected_directional)
    _assert_matches(final, expected_final)
    assert math.isnan(final[0][0].item())
    assert final[0][1].item() == pytest.approx(max(directional[0][1].item(), directional[1][0].item()))


def test_ipsae_scores_every_ligand_atom_and_aligns_on_the_protein():
    torch.manual_seed(1)
    chains = [0] * 30 + [1] * 6
    feats = _ipsae_feats(chains, list(range(30)) + [0] * 6, [PROTEIN] * 30 + [NONPOLYMER] * 6, [6] * 36)
    # ligand PAE above the protein cutoff must still count
    pae = 5 + torch.rand(1, 36, 36) * 20
    final, directional = compute_ipsae(pae, feats, multiplicity=1)
    expected_final, expected_directional = _ipsae_reference(
        pae[0].tolist(), chains, {0: "prot", 1: "lig"}, list(range(36)), [True] * 36
    )
    _assert_matches(directional, expected_directional)
    _assert_matches(final, expected_final)
    assert final[1][0].item() == pytest.approx(directional[0][1].item())


def test_ipsae_counts_a_per_atom_residue_once():
    torch.manual_seed(2)
    # residue 5 of chain 0 is tokenized per atom
    chains = [0] * 33 + [1] * 30
    residue_index = list(range(5)) + [5] * 4 + list(range(6, 30)) + list(range(30))
    feats = _ipsae_feats(chains, residue_index, [PROTEIN] * 63, [6] * 63)
    pae = torch.rand(1, 63, 63) * 20
    final, directional = compute_ipsae(pae, feats, multiplicity=1)
    units = [f"{c}:{r}" for c, r in zip(chains, residue_index)]
    expected_final, expected_directional = _ipsae_reference(
        pae[0].tolist(), chains, {0: "prot", 1: "prot"}, units, [True] * 63
    )
    _assert_matches(directional, expected_directional)
    _assert_matches(final, expected_final)


def test_ipsae_ions_have_no_frame_and_two_ions_have_no_score():
    torch.manual_seed(3)
    chains = [0] * 30 + [1, 2]
    feats = _ipsae_feats(
        chains, list(range(30)) + [0, 0], [PROTEIN] * 30 + [NONPOLYMER] * 2, [6] * 30 + [12, 30]
    )
    pae = torch.rand(1, 32, 32) * 20
    final, directional = compute_ipsae(pae, feats, multiplicity=1)
    assert math.isnan(directional[1][0].item())
    assert math.isnan(final[1][2].item())
    assert final[0][1].item() == pytest.approx(directional[0][1].item())


def test_ipsae_nucleic_acid_uses_the_cutoff_and_a_fixed_d0():
    chains = [0, 1, 1]
    feats = _ipsae_feats(chains, [0, 0, 1], [PROTEIN, DNA, DNA], [6, 6, 6])
    pae = torch.tensor([[[0.0, 2.0, 30.0], [2.0, 0.0, 1.0], [2.0, 1.0, 0.0]]])
    _, directional = compute_ipsae(pae, feats, multiplicity=1)
    # only the first nucleotide passes, at PAE 2 with d0 2
    assert directional[0][1].item() == pytest.approx(0.5)


def test_ipsae_skips_frames_marked_invalid():
    feats = _ipsae_feats([0, 0, 1], [0, 1, 0], [PROTEIN] * 3, [6] * 3)
    pae = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 4.0], [5.0, 5.0, 0.0]]])
    frames = torch.tensor([[False, True, True]])
    _, directional = compute_ipsae(pae, feats, multiplicity=1, frame_mask=frames)
    assert directional[0][1].item() == pytest.approx(1 / 5, abs=1e-5)


def test_ipsae_multiplicity_batches_are_independent():
    torch.manual_seed(5)
    chains = [0] * 30 + [1] * 30
    feats = _ipsae_feats(chains, list(range(30)) * 2, [PROTEIN] * 60, [6] * 60)
    pae = torch.rand(2, 60, 60) * 20
    together, _ = compute_ipsae(pae, feats, multiplicity=2)
    for b in range(2):
        alone, _ = compute_ipsae(pae[b : b + 1], feats, multiplicity=1)
        assert together[0][1][b].item() == pytest.approx(alone[0][1].item())


@pytest.mark.parametrize("mol", [DNA, const.chain_type_ids["RNA"]])
def test_ipsae_long_nucleic_acid_keeps_fixed_d0_and_filters_nonfinite(mol):
    length = 80
    feats = _ipsae_feats(
        [2] + [7] * length, [0] + list(range(length)), [PROTEIN] + [mol] * length,
        [6] * (length + 1),
    )
    pae = torch.full((1, length + 1, length + 1), 20.0)
    pae[0, 0, 1:] = 10.0
    pae[0, 0, 1:4] = torch.tensor([float("-inf"), float("inf"), float("nan")])
    _, directional = compute_ipsae(pae, feats, multiplicity=1)
    assert directional[2][7].item() == pytest.approx(1 / 26)
    assert directional[7][2].item() == 0


@pytest.mark.parametrize("element", [6, 30])
def test_ipsae_requires_finite_pae_to_score_ligands_and_ions(element):
    feats = _ipsae_feats([0, 1], [0, 0], [PROTEIN, NONPOLYMER], [6, element])
    pae = torch.tensor([[[0.0, 12.0], [2.0, 0.0]]])
    final, direction = compute_ipsae(pae, feats, multiplicity=1)
    assert final[0][1].item() == pytest.approx(1 / 37)
    if element == 6:
        assert direction[1][0].item() == pytest.approx(0.5)
    else:
        assert direction[1][0].isnan()
    pae[0, 0, 1] = float("inf")
    with pytest.raises(ValueError, match="Nonfinite ligand/ion PAE"):
        compute_ipsae(pae, feats, multiplicity=1)
    frames = torch.tensor([[False, True]])
    final, _ = compute_ipsae(pae, feats, multiplicity=1, frame_mask=frames)
    assert final[0][1].isnan()


@pytest.mark.parametrize("extra_atom_tokens", [0, 5])
def test_ipsae_protein_d0_counts_only_residues_that_pass(extra_atom_tokens):
    residues = list(range(80)) + [10] * extra_atom_tokens
    length = len(residues)
    feats = _ipsae_feats(
        [0] + [1] * length, [0] + residues, [PROTEIN] * (1 + length),
        [6] * (1 + length),
    )
    pae = torch.full((1, length + 1, length + 1), 15.0)
    passing = torch.tensor(residues) < 50
    pae[0, 0, 1:][passing] = 4.0
    _, directional = compute_ipsae(pae, feats, multiplicity=1)
    d0 = 1.24 * math.cbrt(50 - 15) - 1.8
    assert directional[0][1].item() == pytest.approx(1 / (1 + (4 / d0) ** 2))


def test_ipsae_excludes_padding_in_two_chain_records_with_multiple_samples():
    asym_ids = [[0, 1, 0, 0], [0, 0, 1, 1]]
    first, second = (
        _ipsae_feats(chains, [0, 0, 1, 1], [PROTEIN] * 4, [6] * 4)
        for chains in asym_ids
    )
    feats = {key: torch.cat([first[key], second[key]]) for key in first}
    feats["token_pad_mask"][0, 2:] = False
    # The short record has zero PAE to and from both pad tokens.
    pae = torch.zeros(4, 4, 4)
    for sample, error in enumerate([2.0, 4.0, 6.0, 8.0]):
        length = 2 if sample < 2 else 4
        pae[sample, :length, :length] = error
    expected = torch.tensor([1 / 2, 1 / 5, 1 / 10, 1 / 17])
    final, directional = compute_ipsae(pae, feats, multiplicity=2)
    for table in (final, directional):
        torch.testing.assert_close(table[0][1], expected)
        torch.testing.assert_close(table[1][0], expected)


def test_ipsae_symmetric_orientation_for_every_pair_of_molecule_types():
    # The chains are ordered protein, nucleic acid, ligand, ion, two of each.
    # The later chain would always score better if its frames were chosen.
    chain_ids = [12, 4, 8, 7, 25, 1, 9, 6]
    mol_types = [PROTEIN, PROTEIN, DNA, const.chain_type_ids["RNA"]] + [NONPOLYMER] * 4
    elements = [6, 6, 6, 6, 6, 6, 30, 12]
    feats = _ipsae_feats(chain_ids, [0] * 8, mol_types, elements)
    row_errors = torch.arange(8.0, 0.0, -1)
    pae = row_errors.view(1, 8, 1).expand(1, 8, 8)
    final, directional = compute_ipsae(pae, feats, multiplicity=1)

    for left, right in combinations(range(8), 2):
        a, b = chain_ids[left], chain_ids[right]
        if left == 6:
            assert final[a][b].isnan() and final[b][a].isnan()
        else:
            aligned = right if left // 2 == right // 2 else left
            expected = 1 / (1 + (float(row_errors[aligned]) / 2) ** 2)
            assert final[a][b].item() == pytest.approx(expected)
            assert final[b][a].item() == pytest.approx(expected)
        for aligned, scored in ((left, b), (right, a)):
            got = directional[chain_ids[aligned]][scored].item()
            if aligned >= 6:
                assert math.isnan(got)
            else:
                assert got == pytest.approx(1 / (1 + (float(row_errors[aligned]) / 2) ** 2))
