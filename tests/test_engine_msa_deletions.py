"""Check the installed engine overlay in a clean interpreter, without opt_core/GPU."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_engine_parser_to_features_and_historical_pairing():
    program = r'''
import ast
import copy
from dataclasses import replace
import inspect
import runpy
import sys
import textwrap
from pathlib import Path

from boltz.upstream.bootstrap import install
from boltz.upstream.contract import engine_root, prepare

root, stock, detail = prepare()
install(stock)
assert "torch" not in sys.modules
h = runpy.run_path(sys.argv[1])
np, torch = h["np"], h["torch"]
module = h["featurizerv2"]
reference = sys.modules["boltz.upstream._reference_features"]
from boltz.data.parse.a3m import _parse_a3m
assert Path(sys.modules[_parse_a3m.__module__].__file__) == stock / "boltz/data/parse/a3m.py"

def data(**kw):
    return h["make_data"](parser=_parse_a3m, **kw)

# Live engine function, including the fork's feature/affinity consumers.
for query_insertion in (False, True):
    d = data(query_insertion=query_insertion)
    original = copy.deepcopy(d.msa[0])
    _, counts, _ = h["paired"](module, d)
    torch.testing.assert_close(counts, h["expected_counts"](query_insertion))
    for field in ("residues", "deletions", "sequences"):
        np.testing.assert_array_equal(getattr(d.msa[0], field), getattr(original, field))
    h["test_downstream_deletion_channels_and_padding"](module, query_insertion)
h["test_affinity_deletion_mean_is_populated"]()
for dummy in (False, True):
    h["test_no_insertions_and_dummy_msa_keep_zero_channels"](module, dummy)
assert module.construct_paired_msa.__module__ == "boltz.upstream.msa_features"
correction = next(c for c in detail["feature_corrections"] if c["id"] == "msa-deletions-v1")
assert correction["id"] == module.construct_paired_msa.correction_id == "msa-deletions-v1"
assert correction["source"] == "upstream/msa_features.py"
assert module.process_residue_constraint_features is reference.process_residue_constraint_features

# Compare the unaffected outputs and RNG to actual immutable reference code.
# Unequal chain depths create gapped rows; taxonomy exercises historical pairing.
for chains in (1, 2):
    for insertions in (False, True):
        for random_subset in (False, True):
            d = data(chains=chains, insertions=insertions)
            if chains == 2:
                for msa in d.msa.values():
                    msa.sequences["taxonomy"] = [-1, 11, -1, 22]
                d.msa[1] = replace(d.msa[1], sequences=d.msa[1].sequences[:2])
            old_rng, new_rng = np.random.default_rng(71), np.random.default_rng(71)
            kw = dict(max_seqs=3 if random_subset else 16, random_subset=random_subset)
            old = reference.construct_paired_msa(copy.deepcopy(d), old_rng, **kw)
            new = module.construct_paired_msa(copy.deepcopy(d), new_rng, **kw)
            torch.testing.assert_close(new[0], old[0], rtol=0, atol=0)
            torch.testing.assert_close(new[2], old[2], rtol=0, atol=0)
            assert new_rng.bit_generator.state == old_rng.bit_generator.state
            if not insertions:
                torch.testing.assert_close(new[1], old[1], rtol=0, atol=0)
            elif not random_subset:
                assert new[1].sum() > 0 and old[1].sum() == 0

# Guard the deliberate pinned-code copy: only the two deletion-loop names differ.
def tree(fn):
    return ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
original = tree(reference.construct_paired_msa)
changed = 0
for node in ast.walk(original):
    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Subscript):
        if isinstance(node.value.value, ast.Name) and node.value.value.id == "chain_deletions":
            assert len(node.targets) == 1 and node.targets[0].id == "chain_deletions"
            node.targets[0].id = "seq_deletions"
            changed += 1
    if isinstance(node, ast.For) and isinstance(node.iter, ast.Name) and node.iter.id == "chain_deletions":
        node.iter.id = "seq_deletions"
        changed += 1
assert changed == 2
assert ast.dump(original) == ast.dump(tree(module.construct_paired_msa))
'''
    subprocess.run(
        [sys.executable, "-c", program, str(Path(__file__).with_name("test_msa_deletions.py"))],
        check=True,
        env={**os.environ, "BOLTZ2_OPT": "off"},
    )


@pytest.mark.parametrize("missing", [False, True])
def test_corrected_source_is_hash_verified(tmp_path, missing):
    from boltz.upstream import contract as source_contract

    contract = source_contract.contract()
    correction = next(c for c in contract["feature_corrections"] if c["id"] == "msa-deletions-v1")
    relative = correction["source"]
    if not missing:
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.write_text("# altered derivative\n")
    with pytest.raises(RuntimeError, match="source mismatch"):
        source_contract.verify_files(tmp_path, {relative: contract["fork_files"][relative]})
