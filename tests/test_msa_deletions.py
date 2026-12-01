"""Parser-to-feature regressions for upstream #734 (including training features)."""

import copy
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from boltz.data import const
from boltz.data.feature import featurizer, featurizerv2
from boltz.data.parse.a3m import _parse_a3m

QUERY = "ACDEFGHIKL"


def make_data(query_insertion=False, insertions=True, chains=1, parser=_parse_a3m):
    """Use real parsed arrays, with a deletion-free row between populated rows."""
    rows = [
        ("a" if query_insertion else "") + QUERY,
        "ACDkkEFGHIKM",
        "ACDEYGHIKL",
        "ACDEFmGHIKnN",
    ]
    if not insertions:
        rows = ["".join(c for c in row if not c.islower()) for row in rows]
    text = "".join(f">seq{i}\n{row}\n" for i, row in enumerate(rows))
    msas = {i: parser(io.StringIO(text), taxonomy=None) for i in range(chains)}
    residues = np.zeros(len(QUERY) * chains, dtype=[("res_type", "i1")])
    residues["res_type"] = [
        const.token_ids[const.prot_letter_to_token[c]] for c in QUERY * chains
    ]
    chain_array = np.zeros(chains, dtype=[("res_idx", "i4"), ("res_num", "i4")])
    chain_array["res_idx"] = np.arange(chains) * len(QUERY)
    chain_array["res_num"] = len(QUERY)
    tokens = np.zeros(len(residues), dtype=[("asym_id", "i4"), ("res_idx", "i4")])
    tokens["asym_id"] = np.repeat(np.arange(chains), len(QUERY))
    tokens["res_idx"] = np.tile(np.arange(len(QUERY)), chains)
    return SimpleNamespace(
        tokens=tokens,
        structure=SimpleNamespace(chains=chain_array, residues=residues),
        msa=msas,
        record=SimpleNamespace(id="deletions"),
    )


def expected_counts(query_insertion=False):
    counts = torch.zeros((len(QUERY), 4))
    counts[0, 0] = int(query_insertion)
    counts[3, 1] = 2
    counts[5, 3] = 1
    counts[9, 3] = 1
    return counts


def paired(module, data, **kwargs):
    args = (data, np.random.default_rng(17)) if module is featurizerv2 else (data,)
    return module.construct_paired_msa(*args, max_seqs=16, **kwargs)


def features(module, data, **kwargs):
    args = (data, np.random.default_rng(17)) if module is featurizerv2 else (data,)
    return module.process_msa_features(
        *args, max_seqs_batch=16, max_seqs=6, **kwargs
    )


@pytest.mark.parametrize("module", [featurizer, featurizerv2])
@pytest.mark.parametrize("query_insertion", [False, True])
def test_each_sequence_keeps_its_deletion_range(module, query_insertion):
    data = make_data(query_insertion=query_insertion)
    original = copy.deepcopy(data.msa[0])
    msa, deletion, paired_mask = paired(module, data)
    torch.testing.assert_close(deletion, expected_counts(query_insertion))
    np.testing.assert_array_equal(msa[:, 0], data.structure.residues["res_type"])
    assert paired_mask.shape == deletion.shape
    for field in ("sequences", "residues", "deletions"):
        np.testing.assert_array_equal(getattr(data.msa[0], field), getattr(original, field))


@pytest.mark.parametrize("module", [featurizer, featurizerv2])
@pytest.mark.parametrize("query_insertion", [False, True])
def test_downstream_deletion_channels_and_padding(module, query_insertion):
    output = features(
        module, make_data(query_insertion=query_insertion),
        max_tokens=12, pad_to_max_seqs=True,
    )
    raw = expected_counts(query_insertion).T
    transformed = np.pi / 2 * torch.atan(raw / 3)
    torch.testing.assert_close(output["has_deletion"][:4, :10], raw > 0)
    torch.testing.assert_close(output["deletion_value"][:4, :10], transformed)
    torch.testing.assert_close(output["deletion_mean"][:10], transformed.mean(dim=0))
    for name in ("has_deletion", "deletion_value"):
        assert not output[name][4:].any()
        assert not output[name][:, 10:].any()
    assert not output["deletion_mean"][10:].any()


def test_affinity_deletion_mean_is_populated():
    output = features(featurizerv2, make_data(), affinity=True)
    transformed = np.pi / 2 * torch.atan(expected_counts().T / 3)
    torch.testing.assert_close(output["deletion_mean_affinity"], transformed.mean(dim=0))


@pytest.mark.parametrize("module", [featurizer, featurizerv2])
@pytest.mark.parametrize("dummy", [False, True])
def test_no_insertions_and_dummy_msa_keep_zero_channels(module, dummy):
    data = make_data(insertions=False)
    if dummy:
        data.msa = {}
    output = features(module, data)
    for name in ("has_deletion", "deletion_value", "deletion_mean"):
        assert not output[name].any()


@pytest.mark.parametrize("module", [featurizer, featurizerv2])
def test_trimmed_query_preserves_in_window_deletions(module):
    data = make_data(query_insertion=True)
    # Window [2:8] discards the query insertion at 0 and remaps homologs' 3/5.
    data.structure.residues = data.structure.residues[2:8].copy()
    data.structure.chains["res_num"] = 6
    data.tokens = data.tokens[:6].copy()
    _, deletion, _ = paired(module, data)
    torch.testing.assert_close(deletion, expected_counts(True)[2:8])


@pytest.mark.parametrize("module", [featurizer, featurizerv2])
def test_csv_parsed_insertions_reach_features(module, tmp_path):
    from boltz.data.parse.csv import parse_csv

    path = tmp_path / "msa.csv"
    path.write_text("key,sequence\n-1,ACDEFGHIKL\n-1,ACDkkEFGHIKM\n")
    data = make_data()
    data.msa[0] = parse_csv(path, max_seqs=None)
    _, deletion, _ = paired(module, data)
    expected = torch.zeros((10, 2))
    expected[3, 1] = 2
    torch.testing.assert_close(deletion, expected)


@pytest.mark.parametrize("module", [featurizer, featurizerv2])
def test_residues_pair_masks_and_selection_are_preserved(module):
    data = make_data()
    rows = data.msa[0].residues["res_type"].reshape(4, 10)
    if module is featurizerv2:
        rng = np.random.default_rng(41)
        expected_rng = np.random.default_rng(41)
        selected = [0, *expected_rng.choice(np.arange(1, 4), size=2, replace=False)]
        msa, counts, mask = module.construct_paired_msa(
            data, rng, max_seqs=3, random_subset=True
        )
        assert rng.bit_generator.state == expected_rng.bit_generator.state
    else:
        selected = [0, 1, 2]
        msa, counts, mask = module.construct_paired_msa(data, max_seqs=3)
    np.testing.assert_array_equal(msa.T, rows[selected])
    torch.testing.assert_close(counts, expected_counts()[:, selected])
    expected_mask = torch.zeros_like(mask)
    expected_mask[:, 0] = 1
    torch.testing.assert_close(mask, expected_mask)
