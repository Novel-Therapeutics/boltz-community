"""Tests for boltz.data.parse.csv — parse_csv."""

import csv
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from boltz.data import const
from boltz.data.parse.a3m import parse_a3m
from boltz.data.parse.csv import parse_csv


@pytest.fixture
def basic_csv(tmp_path):
    """Create a basic CSV file with sequence and key columns."""
    content = "key,sequence\n123,ACDEF\n456,GHIKL\n789,MNPQR\n"
    p = tmp_path / "test.csv"
    p.write_text(content)
    return p


@pytest.fixture
def invalid_csv(tmp_path):
    """Create a CSV with wrong column names."""
    content = "name,seq\nfoo,ACDEF\n"
    p = tmp_path / "test_invalid.csv"
    p.write_text(content)
    return p


@pytest.fixture
def duplicate_csv(tmp_path):
    """Create a CSV with duplicate sequences, some paired some unpaired."""
    content = "key,sequence\n123,ACDEF\nnan,ACDEF\n456,ACDEF\nnan,GHIKL\nnan,GHIKL\n"
    p = tmp_path / "test_dup.csv"
    p.write_text(content)
    return p


class TestParseCsv:
    """Tests for parse_csv."""

    def test_basic(self, basic_csv):
        """Synthetic CSV → valid MSA structure."""
        msa = parse_csv(basic_csv, max_seqs=None)

        assert len(msa.sequences) == 3
        assert len(msa.residues) > 0
        # Each sequence has 5 residues
        for seq in msa.sequences:
            length = seq["res_end"] - seq["res_start"]
            assert length == 5

    def test_invalid_columns(self, invalid_csv):
        """Wrong column names → ValueError."""
        with pytest.raises(ValueError, match="Invalid CSV format"):
            parse_csv(invalid_csv)

    def test_taxonomy_key(self, basic_csv):
        """Non-NaN key → taxonomy in MSASequence."""
        msa = parse_csv(basic_csv, max_seqs=None)

        # All keys are numeric strings, should be stored as taxonomy_id
        for seq in msa.sequences:
            assert seq["taxonomy"] != -1

    def test_duplicate_handling(self, duplicate_csv):
        """Unpaired duplicates skipped, paired kept."""
        msa = parse_csv(duplicate_csv, max_seqs=None)

        # "ACDEF" appears 3 times: keys 123, nan, 456
        # First occurrence (key=123) is kept
        # Second (nan) is unpaired duplicate → skipped
        # Third (key=456) is paired → kept
        # "GHIKL" appears twice with nan → second is unpaired duplicate → skipped
        # So we expect: ACDEF(123), ACDEF(456), GHIKL(nan) = 3 sequences
        assert len(msa.sequences) == 3


@pytest.mark.parametrize("sequence", ["NA", "NAN", "NaN", "nan", "NULL"])
def test_na_like_sequences_match_a3m(tmp_path, sequence):
    """Preserve text, including A3M-style lowercase insertion semantics."""
    csv_path = tmp_path / "msa.csv"
    csv_path.write_text(f"sequence,key\n{sequence},\n")
    a3m_path = tmp_path / "msa.a3m"
    a3m_path.write_text(f">query\n{sequence}\n")
    actual = parse_csv(csv_path)
    expected = parse_a3m(a3m_path, taxonomy=None)
    for field in ("residues", "deletions", "sequences"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


def test_blank_cells_and_limits(tmp_path):
    """Blank and duplicate rows do not consume retained-sequence slots."""
    path = tmp_path / "msa.csv"
    path.write_text('sequence,key\n,123\n"",456\n   ,789\n ACD ,\nACD,\nEFG,\nHIK,\n')
    actual = parse_csv(path, max_seqs=2)
    assert actual.sequences.tolist() == [(0, -1, 0, 3, 0, 0), (1, -1, 3, 6, 0, 0)]
    expected = [const.token_ids[const.prot_letter_to_token[c]] for c in "ACDEFG"]
    assert actual.residues["res_type"].tolist() == expected
    assert len(actual.deletions) == 0


def test_numeric_and_missing_keys(tmp_path):
    """Sequence conversion leaves numeric and missing-key inference unchanged."""
    path = tmp_path / "msa.csv"
    path.write_text("sequence,key\nNA,123\nACD,\nEFG,NA\nHIK,-1\n")
    actual = parse_csv(path)
    assert actual.sequences["taxonomy"].tolist() == [123, -1, -1, -1]


@pytest.mark.parametrize("max_seqs", [None, 2])
def test_paired_duplicates_normalization_and_limits(tmp_path, max_seqs):
    """Keep paired duplicates while normalizing gaps/case for deduplication."""
    path = tmp_path / "msa.csv"
    path.write_text("key,sequence\n123,A-CD\n456,ACD\n,ACD\n,acD\n,EFG\n")
    actual = parse_csv(path, max_seqs=max_seqs)
    expected = [(0, 123, 0, 4, 0, 0), (1, 456, 4, 7, 0, 0)]
    if max_seqs is None:
        expected.append((2, -1, 7, 10, 0, 0))
    assert actual.sequences.tolist() == expected


def test_trimming_insertions_and_offsets(tmp_path):
    """Preserve exact residue, deletion and sequence offsets across rows."""
    path = tmp_path / "msa.csv"
    path.write_text('sequence,key\n"  aACdd-D  ",123\n" EfgF ",456\n')
    actual = parse_csv(path)
    expected = [const.token_ids[const.prot_letter_to_token[c]] for c in "AC-DEF"]
    assert actual.residues["res_type"].tolist() == expected
    assert actual.deletions.tolist() == [(0, 1), (2, 2), (1, 2)]
    assert actual.sequences.tolist() == [(0, 123, 0, 4, 0, 2), (1, 456, 4, 6, 2, 3)]


@pytest.mark.parametrize(
    "content",
    ["residues,key\nACD,\n", "sequence\nACD\n", "sequence,key,extra\nACD,,x\n"],
)
def test_required_columns(tmp_path, content):
    """Reject missing, renamed and additional columns with the existing error."""
    path = tmp_path / "msa.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match="Invalid CSV format"):
        parse_csv(path)


@pytest.mark.parametrize(
    "keys", [None, ["123", "456"], ["123", "NA", "", "-1"], ["", "NA", "NULL"]]
)
def test_default_key_inference_is_preserved(tmp_path, monkeypatch, keys):
    """Keep the exact pandas key Series while preserving every sequence cell."""
    from pandas._libs.parsers import STR_NA_VALUES

    if keys is None:
        keys = sorted(STR_NA_VALUES)
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(["sequence", "key"])
    sequences = ["NA", "NAN", "NaN", "nan", "NULL", ""]
    rows = [(sequences[i % len(sequences)], key) for i, key in enumerate(keys)]
    writer.writerows(rows)
    path = tmp_path / "msa.csv"
    path.write_text(stream.getvalue())
    expected = pd.read_csv(path)["key"]
    read_csv = pd.read_csv
    captured = []

    def capture_csv(*args, **kwargs):
        result = read_csv(*args, **kwargs)
        captured.append(result.copy())
        return result

    monkeypatch.setattr(pd, "read_csv", capture_csv)
    parse_csv(path)
    pd.testing.assert_series_equal(captured[0]["key"], expected)
    assert captured[0]["sequence"].tolist() == [sequence for sequence, _ in rows]
