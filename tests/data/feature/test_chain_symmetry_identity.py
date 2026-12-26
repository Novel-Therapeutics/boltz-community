"""Regressions for chain symmetry, crop indices, and covalent edges."""

import itertools
import random
from collections.abc import Callable, Iterator
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from boltz.data import const, mol
from boltz.data.feature import symmetry
from boltz.data.types import Atom, BondV2, Chain, Token

DEFAULT_CAP = 100


@pytest.fixture
def preserve_random_state() -> Iterator[None]:
    """Keep the production sampler's global RNG local to each test."""
    state = random.getstate()
    try:
        yield
    finally:
        random.setstate(state)


@pytest.fixture(
    params=[
        pytest.param((symmetry, "chain_symmetries"), id="boltz1"),
        pytest.param((mol, "chain_swaps"), id="boltz2"),
    ]
)
def feature_helper(request: pytest.FixtureRequest) -> tuple[ModuleType, str]:
    """Supply the two public producers and their respective candidate keys."""
    return request.param


def _crop(
    entities: tuple[int, ...], atom_counts: tuple[int, ...], in_crop: tuple[int, ...]
) -> SimpleNamespace:
    chains = np.zeros(len(entities), dtype=Chain)
    chains["asym_id"] = 10 + np.arange(len(entities))
    chains["entity_id"] = entities
    chains["atom_num"] = atom_counts
    chains["atom_idx"] = list(itertools.accumulate(atom_counts, initial=0))[:-1]
    chains["mol_type"] = const.chain_type_ids["PROTEIN"]

    atoms = np.zeros(sum(atom_counts), dtype=Atom)
    atoms["is_present"] = True
    tokens = np.zeros(len(in_crop), dtype=Token)
    for field in ("asym_id", "atom_idx", "atom_num"):
        tokens[field] = chains[field][list(in_crop)]
    structure = SimpleNamespace(
        chains=chains,
        atoms=atoms,
        bonds=np.zeros(0, BondV2),
        mask=np.ones(len(chains), dtype=bool),
    )
    return SimpleNamespace(structure=structure, tokens=tokens)


@pytest.mark.usefixtures("preserve_random_state")
@pytest.mark.parametrize(
    ("n_chains", "in_crop", "cap", "prefix_stats"),
    [
        pytest.param(3, (0, 1, 2), 1, (2, True), id="cap-one"),
        pytest.param(3, (0, 1, 2), 2, (5, True), id="cap-two"),
        pytest.param(7, (0, 1, 2, 3), 100, (348, True), id="first-four"),
        pytest.param(7, (3, 4, 5, 6), 100, (348, False), id="last-four"),
        pytest.param(6, (2, 3, 4, 5), 6, (6, False), id="full-prefix-miss"),
        pytest.param(5, (1, 2, 3, 4), 4, (2, False), id="spare-capacity-miss"),
        pytest.param(7, (1, 2, 3, 4, 5, 6), 100, (0, False), id="no-legal-prefix"),
        pytest.param(3, (0, 1, 2), 6, (6, True), id="full-prefix-hit"),
        pytest.param(3, (0, 1, 2), 100, (6, True), id="whole-product"),
    ],
)
def test_identity_retention_and_legacy_sampling(
    feature_helper: tuple[ModuleType, str],
    n_chains: int,
    in_crop: tuple[int, ...],
    cap: int,
    prefix_stats: tuple[int, bool],
) -> None:
    """Each miss repairs one slot and continues from the legacy RNG state."""
    module, candidate_key = feature_helper
    crop = _crop((0,) * n_chains, (2,) * n_chains, in_crop)
    identity = tuple((2 * i, 2 * i + 2, 2 * i, 2 * i + 2, i, i) for i in in_crop)

    # In this homomer each in-crop position can use any chain. Enumerate
    # index assignments alone as a reference for the old bounded sampler.
    candidates = itertools.product(range(n_chains), repeat=len(in_crop))
    legal = [
        row
        for row in itertools.islice(candidates, 10 * cap)
        if len(set(row)) == len(row)
    ]
    assert (len(legal), in_crop in legal) == prefix_stats

    for seed in range(12):
        reference_rng = random.Random(seed)  # noqa: S311
        legacy = reference_rng.sample(legal, cap) if len(legal) > cap else legal
        random.seed(seed)
        features = (
            module.get_chain_symmetries(crop)
            if cap == DEFAULT_CAP
            else module.get_chain_symmetries(crop, cap)
        )
        actual = features[candidate_key]
        assert random.getstate() == reference_rng.getstate(), seed
        assert actual.count(identity) == 1, seed
        assert 1 <= len(actual) <= cap
        assert len(actual) == len(set(actual))

        destinations = []
        for row in actual:
            assert tuple(swap[-2] for swap in row) == in_crop
            assert len({swap[-1] for swap in row}) == len(row)
            for start, end, other_start, other_end, src, dst in row:
                assert 0 <= dst < n_chains
                assert (start, end) == (2 * src, 2 * src + 2)
                assert (other_start, other_end) == (2 * dst, 2 * dst + 2)
            destinations.append(tuple(swap[-1] for swap in row))
        if in_crop in legacy:
            assert destinations == legacy, seed
        else:
            assert destinations[:-1] == legacy[: cap - 1], seed
            assert destinations[-1] == in_crop


def test_mixed_entities_different_atom_counts_and_group_metadata(
    feature_helper: tuple[ModuleType, str],
) -> None:
    """Only matching entity and chain lengths supply alternatives."""
    module, candidate_key = feature_helper
    crop = _crop((1, 2, 1, 1, 3), (2, 4, 2, 3, 1), (1, 2, 3))
    features = module.get_chain_symmetries(crop)

    unique_entity = (2, 6, 2, 6, 1, 1)
    different_length = (8, 11, 8, 11, 3, 3)
    assert features[candidate_key] == [
        (unique_entity, (6, 8, 0, 2, 2, 0), different_length),
        (unique_entity, (6, 8, 6, 8, 2, 2), different_length),
    ]
    if candidate_key == "chain_swaps":
        protein = const.chain_type_ids["PROTEIN"]
        assert features["chain_symmetries"] == [
            [(0, 0, 2, False, protein), (2, 6, 8, True, protein)],
            [(1, 2, 6, True, protein)],
            [(3, 8, 11, True, protein)],
        ]


@pytest.fixture
def crop_with_masked_copy() -> SimpleNamespace:
    """Supply a masked row before the source and a valid uncropped copy."""
    crop = _crop((0, 0, 0, 1), (2, 2, 2, 2), (1, 3))
    crop.structure.mask[0] = False
    crop.structure.atoms["coords"] = [
        (5, 0, 0),
        (6, 0, 0),
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
        (3, 0, 0),
        (0, 2, 0),
        (0, 0, 3),
    ]
    return crop


@pytest.mark.usefixtures("preserve_random_state")
def test_masked_chain_excluded_from_swaps_and_groups(
    feature_helper: tuple[ModuleType, str], crop_with_masked_copy: SimpleNamespace
) -> None:
    """Filter by the original chain row and preserve atom and crop indices."""
    module, candidate_key = feature_helper
    crop = crop_with_masked_copy
    crop.structure.atoms["is_present"][0] = False
    crop.structure.bonds = np.array([(11, 13, 0, 1, 3, 7, 1)], dtype=BondV2)
    features = module.get_chain_symmetries(crop)

    anchor = (6, 8, 6, 8, 3, 3)
    identity = ((2, 4, 2, 4, 1, 1), anchor)
    uncropped = ((2, 4, 4, 6, 1, 2), anchor)
    assert features[candidate_key] == [identity, uncropped]

    random.seed(0)  # Sampling would select the uncropped copy at cap one.
    assert module.get_chain_symmetries(crop, 1)[candidate_key] == [identity]

    torch.testing.assert_close(
        features["all_coords"], torch.tensor(crop.structure.atoms["coords"])
    )
    torch.testing.assert_close(
        features["all_resolved_mask"],
        torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    torch.testing.assert_close(
        features["crop_to_all_atom_map"], torch.tensor([2.0, 3.0, 6.0, 7.0])
    )

    if candidate_key == "chain_swaps":
        protein = const.chain_type_ids["PROTEIN"]
        assert features["chain_symmetries"] == [
            [(1, 2, 4, True, protein), (2, 4, 6, False, protein)],
            [(3, 6, 8, True, protein)],
        ]
        torch.testing.assert_close(
            features["connections_edge_index"], torch.tensor([[1], [3]])
        )


@pytest.mark.parametrize("reorder_chains", [False, True])
def test_boltz2_connections_keep_covalent_bonds_inside_crop(
    reorder_chains: bool,
) -> None:
    """Map both endpoints by original atom ID and preserve retained bond order."""
    crop = _crop((0, 1, 2, 3), (2, 3, 2, 2), (1, 1, 3))
    # Retain two one-atom residues and omit a third in the same chain.
    crop.tokens["atom_num"][:2] = 1
    crop.tokens["atom_idx"][1] = 3
    crop.tokens["res_idx"][1:] = [1, 3]
    crop.structure.mask[0] = False
    crop.structure.bonds = np.array(
        [
            (11, 11, 0, 1, 2, 3, 1),  # Retained inter-residue bond to crop index 0.
            (10, 13, 0, 3, 0, 8, 1),  # Masked chain at the first endpoint.
            (13, 11, 3, 2, 8, 4, 1),  # Omitted residue at the second endpoint.
            (13, 11, 3, 0, 7, 2, 1),  # Retained inter-chain bond to crop index 0.
            (13, 13, 3, 3, 7, 8, 1),  # Same residue, even though both atoms are kept.
            (12, 11, 0, 1, 5, 3, 1),  # Valid uncropped chain at the first endpoint.
            (11, 13, 1, 3, 3, 8, 1),  # Another retained inter-chain bond.
        ],
        dtype=BondV2,
    )

    expected_backmap = [2.0, 3.0, 7.0, 8.0]
    if reorder_chains:
        order = [1, 3, 0, 2]
        crop.structure.chains = crop.structure.chains[order]
        crop.structure.mask = crop.structure.mask[order]
        expected_backmap = [0.0, 1.0, 3.0, 4.0]

    features = mol.get_chain_symmetries(crop)

    torch.testing.assert_close(
        features["crop_to_all_atom_map"], torch.tensor(expected_backmap)
    )
    torch.testing.assert_close(
        features["connections_edge_index"], torch.tensor([[0, 2, 1], [1, 0, 3]])
    )


@pytest.mark.parametrize("with_bond", [False, True])
def test_boltz2_connections_keep_empty_representation(with_bond: bool) -> None:
    """Use the same empty tensor whether bonds are absent or all excluded."""
    crop = _crop((0, 1), (2, 2), (0,))
    if with_bond:
        crop.structure.bonds = np.array([(10, 11, 0, 0, 1, 2, 1)], dtype=BondV2)

    features = mol.get_chain_symmetries(crop)

    torch.testing.assert_close(
        features["connections_edge_index"], torch.empty((2, 0), dtype=torch.float64)
    )


def test_none_mask_keeps_all_chains_eligible(
    feature_helper: tuple[ModuleType, str], crop_with_masked_copy: SimpleNamespace
) -> None:
    """An explicit None acts as an all-true mask in each producer."""
    module, candidate_key = feature_helper
    crop = crop_with_masked_copy
    crop.structure.mask = None
    features = module.get_chain_symmetries(crop)

    anchor = (6, 8, 6, 8, 3, 3)
    assert features[candidate_key] == [
        ((2, 4, 0, 2, 1, 0), anchor),
        ((2, 4, 2, 4, 1, 1), anchor),
        ((2, 4, 4, 6, 1, 2), anchor),
    ]
    if candidate_key == "chain_swaps":
        protein = const.chain_type_ids["PROTEIN"]
        assert features["chain_symmetries"] == [
            [
                (0, 0, 2, False, protein),
                (1, 2, 4, True, protein),
                (2, 4, 6, False, protein),
            ],
            [(3, 6, 8, True, protein)],
        ]


@pytest.mark.usefixtures("preserve_random_state")
def test_nonpositive_cap_preserves_existing_behavior(
    feature_helper: tuple[ModuleType, str],
) -> None:
    """Zero returns the sentinel and a negative cap remains invalid."""
    module, candidate_key = feature_helper
    crop = _crop((0, 1), (2, 3), (0, 1))
    state = random.getstate()
    assert module.get_chain_symmetries(crop, 0)[candidate_key] == [[]]
    assert random.getstate() == state
    with pytest.raises(ValueError, match="islice"):
        module.get_chain_symmetries(crop, -1)


@pytest.fixture(
    params=[
        pytest.param(
            (symmetry, symmetry.minimum_lddt_symmetry_coords), id="boltz1-lddt"
        ),
        pytest.param((symmetry, symmetry.minimum_symmetry_coords), id="boltz1-rmsd"),
        pytest.param((mol, mol.minimum_lddt_symmetry_coords), id="boltz2-lddt"),
    ]
)
def matcher(request: pytest.FixtureRequest) -> tuple[ModuleType, Callable]:
    """Supply each matcher with the producer of its input features."""
    return request.param


@pytest.mark.usefixtures("preserve_random_state")
def test_matchers_can_choose_the_original_mapping(
    matcher: tuple[ModuleType, Callable],
) -> None:
    """The original mapping uniquely matches six resolved asymmetric atoms."""
    module, consumer = matcher
    crop = _crop((0, 0, 0), (2, 2, 2), (0, 1, 2))
    crop.structure.atoms["coords"] = [
        (0, 0, 0),
        (1, 0, 0),
        (2, 4, 1),
        (2, 1, 1),
        (6, 0, 3),
        (9, 1, 6),
    ]
    coords = torch.tensor(crop.structure.atoms["coords"]).unsqueeze(0)
    dists = torch.cdist(coords, coords)
    # The distinct within-chain distances differ by more than 0.5 Å, so
    # every nonidentity permutation loses at least one lDDT threshold.
    lddt_cutoff = 15.0
    lddt_first_threshold = 0.5
    assert dists.max() < lddt_cutoff
    within_chain = dists[0, [0, 2, 4], [1, 3, 5]]
    assert torch.all(torch.diff(within_chain) > lddt_first_threshold)

    random.seed(0)  # The legacy cap-two sample contains only nonidentity swaps.
    features = {
        key: [value] for key, value in module.get_chain_symmetries(crop, 2).items()
    }
    features["amino_acids_symmetries"] = [[]]
    features["ligand_symmetries"] = [[]]
    features["atom_to_token"] = torch.eye(3).repeat_interleave(2, dim=0).unsqueeze(0)
    features["mol_type"] = torch.full((1, 3), const.chain_type_ids["PROTEIN"])
    matched, *_, resolved = consumer(coords, features, 0)
    torch.testing.assert_close(matched, coords, atol=1e-5, rtol=0)
    assert resolved.all()


@pytest.mark.parametrize(
    "predicted_copy", [pytest.param(0, id="masked"), pytest.param(2, id="valid")]
)
def test_matchers_choose_eligible_target_geometry(
    matcher: tuple[ModuleType, Callable],
    crop_with_masked_copy: SimpleNamespace,
    predicted_copy: int,
) -> None:
    """Only eligible geometry can win, including from outside the crop."""
    module, consumer = matcher
    crop = crop_with_masked_copy
    features = {
        key: [value] for key, value in module.get_chain_symmetries(crop).items()
    }
    features["amino_acids_symmetries"] = [[]]
    features["ligand_symmetries"] = [[]]
    features["atom_to_token"] = torch.eye(2).repeat_interleave(2, dim=0).unsqueeze(0)
    features["mol_type"] = torch.full((1, 2), const.chain_type_ids["PROTEIN"])

    # All three reference geometries have four resolved atoms with distinct
    # distances to the in-crop anchor within the lDDT cutoff.
    all_coords = torch.tensor(crop.structure.atoms["coords"]).reshape(4, 2, 3)
    anchor = all_coords[3]
    predicted = torch.cat((all_coords[predicted_copy], anchor)).unsqueeze(0)
    expected = torch.cat((all_coords[2], anchor)).unsqueeze(0)
    matched, *_, resolved = consumer(predicted, features, 0)

    # Boltz-1 may return rigidly aligned coordinates.
    torch.testing.assert_close(
        torch.cdist(matched, matched),
        torch.cdist(expected, expected),
        atol=1e-5,
        rtol=0,
    )
    assert resolved.all()
