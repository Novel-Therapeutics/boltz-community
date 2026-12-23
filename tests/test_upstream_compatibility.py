"""The compatibility boundary must fail closed before torch/model imports."""

import subprocess
import sys
from pathlib import Path

import pytest

from boltz.upstream import contract as source_contract


def test_reviewed_fork_sources_match_contract():
    c = source_contract.contract()
    root = Path(source_contract.__file__).resolve().parents[1]
    source_contract.verify_files(root, c["fork_files"])
    assert {p.relative_to(root).as_posix() for p in root.rglob("*.py")} == set(
        c["fork_files"]
    )


def test_modified_source_is_refused(tmp_path):
    p = tmp_path / "provider.py"
    p.write_text("old")
    expected = {p.name: source_contract.digest(p)}
    p.write_text("new")
    with pytest.raises(RuntimeError, match="source mismatch"):
        source_contract.verify_files(tmp_path, expected)


def test_missing_source_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="source mismatch"):
        source_contract.verify_files(tmp_path, {"missing.py": "0" * 64})


def test_reference_core_inventory():
    c = source_contract.contract()
    assert len(c["stock_files"]) == 18
    assert "boltz.model.layers.pairformer" in c["numeric_modules"]
    assert "boltz.data.parse.csv" not in c["numeric_modules"]
    assert c["stock_files"]["boltz/data/parse/csv.py"] == (
        "1dcabcac95b69e37336a112bf237ddfe8fb3c4b68d4a0277608a02f6cac8aa9c"
    )
    for name in c["numeric_modules"]:
        assert name.replace(".", "/") + ".py" in c["stock_files"]
    # Original forward is loaded separately; it must be in the same wheel.
    assert "boltz/model/models/boltz2.py" in c["stock_files"]


def test_bootstrap_import_does_not_import_torch():
    program = (
        "import sys; import boltz.upstream.bootstrap; assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", program], check=True)


def test_engine_uses_shared_interface_parsers(tmp_path):
    """Engine bootstrap uses the fixed library parsers without a numeric overlay."""
    program = r"""
from pathlib import Path
import runpy
import sys
from boltz.upstream.bootstrap import install
from boltz.upstream.contract import prepare

_, reference, detail = prepare()
install(reference)
from boltz.data.parse import mmcif, pdb, schema

fork = reference.parents[1]
for module in (mmcif, pdb, schema):
    relative = module.__name__.replace("boltz.", "", 1).replace(".", "/") + ".py"
    assert Path(module.__file__).resolve() == fork / relative
    assert module.__name__ not in detail["numeric_overlays"]
assert pdb.parse_mmcif is mmcif.parse_mmcif
assert schema.parse_mmcif is mmcif.parse_mmcif
assert schema.parse_pdb is pdb.parse_pdb

helpers = runpy.run_path(sys.argv[1])
paths = helpers["_write_dimer_files"](Path(sys.argv[2]))
for extension, parse in (("cif", mmcif.parse_mmcif), ("pdb", pdb.parse_pdb)):
    parsed = parse(str(paths[extension]), mols={"ALA": helpers["_make_ala_mol"]()}, use_assembly=False)
    assert len(parsed.data.chains) == 2
    assert parsed.data.interfaces.tolist() == [(0, 1)]
    assert parsed.info.num_interfaces == 1
"""
    helpers = Path(__file__).parent / "data/parse/test_mmcif_parser.py"
    subprocess.run(
        [sys.executable, "-c", program, str(helpers), str(tmp_path)], check=True
    )


def test_engine_csv_conversion_and_reference_parity(tmp_path):
    """Actual engine imports share conversion and retain historical deduplication."""
    program = r"""
import importlib.util
from pathlib import Path
import sys
import numpy as np
from boltz.upstream.bootstrap import install
from boltz.upstream.contract import prepare

_, reference, detail = prepare()
install(reference)
assert "torch" not in sys.modules
from boltz.data.parse import csv
from boltz.data.parse.a3m import parse_a3m
assert Path(csv.__file__).resolve() == reference.parents[1] / "data/parse/csv.py"
assert any("boltz.data.parse.csv.parse_csv" in entry for entry in detail["function_overlays"])
assert "boltz.data.parse.csv" not in detail["numeric_overlays"]
correction = next(c for c in detail["feature_corrections"] if c["id"] == "csv-sequence-text-v1")
assert correction["source"] == "data/parse/csv.py"

root = Path(sys.argv[1])
path = root / "msa.csv"
a3m = root / "msa.a3m"
def equal(actual, expected):
    for field in ("residues", "deletions", "sequences"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))

for sequence in ("NA", "NAN", "NaN", "nan", "NULL", "aACdd-D"):
    path.write_text(f"sequence,key\n{sequence},\n")
    a3m.write_text(f">query\n{sequence}\n")
    equal(csv.parse_csv(path), parse_a3m(a3m, taxonomy=None))

path.write_text('sequence,key\n,123\n"",456\n   ,789\n ACD ,123\nACD,456\nacD,\nEFG,\nHIK,\n')
assert csv.parse_csv(path, max_seqs=2).sequences.tolist() == [
    (0, 123, 0, 3, 0, 0), (1, -1, 3, 6, 0, 0)
]
path.write_text("sequence,key\nNA,123\nACD,\nEFG,NA\nHIK,-1\n")
assert csv.parse_csv(path).sequences["taxonomy"].tolist() == [123, -1, -1, -1]
for content in ("residues,key\nACD,\n", "sequence\nACD\n", "sequence,key,extra\nACD,,x\n"):
    path.write_text(content)
    try:
        csv.parse_csv(path)
    except ValueError as error:
        assert "Invalid CSV format" in str(error)
    else:
        raise AssertionError("invalid columns accepted")

# Reference source remains immutable and supplies the pre-correction oracle.
spec = importlib.util.spec_from_file_location("original_csv", reference / "boltz/data/parse/csv.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
corpus = [
    "sequence,key\nACD,\nEFG,\n",
    "key,sequence\n0,ACD\n1,A-CD\n2,EFG\n,EFG\n",
    'sequence,key\n" aACdd-D ",123\nEfgF,\nHIK,NA\n',
    "sequence,key\nACD,123\nACD,456\nACD,\nacD,\nEFG,\nHIK,\n",
]
for content in corpus:
    path.write_text(content)
    for limit in (None, 1, 2, 10):
        equal(csv.parse_csv(path, max_seqs=limit), original.parse_csv(path, max_seqs=limit))

# The original CLI captures the wrapper, rather than the native duplicate policy.
from boltz import main
assert main.parse_csv is csv.parse_csv
path.write_text("sequence,key\nACD,123\nACD,456\nEFG,\n")
assert main.parse_csv(path).sequences["taxonomy"].tolist() == [123, -1]
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True)


def test_late_install_refused(monkeypatch, tmp_path):
    from boltz.upstream.bootstrap import install

    monkeypatch.setitem(sys.modules, "boltz.model.example", object())
    with pytest.raises(RuntimeError, match="fresh interpreter"):
        install(tmp_path)


def test_overlay_precedes_normal_path_loader(tmp_path):
    # Test in a fresh process, without importing any real model or requiring torch.
    program = """
import importlib.util, pathlib, sys
from boltz.upstream.bootstrap import install
root = pathlib.Path(sys.argv[1]); install(root)
spec = importlib.util.find_spec("boltz.main")
assert spec.origin == str(root / "boltz/main.py"), spec.origin
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True)


def test_foreign_already_loaded_engine_refused(monkeypatch, tmp_path):
    import types

    foreign = types.ModuleType("boltz2_opt")
    foreign.__file__ = str(tmp_path / "another-checkout/boltz2_opt/__init__.py")
    monkeypatch.setitem(sys.modules, "boltz2_opt", foreign)
    with pytest.raises(RuntimeError, match="another source"):
        source_contract.verify_loaded_engine(tmp_path / "pinned")


def test_late_parser_install_refused(monkeypatch, tmp_path):
    from boltz.upstream.bootstrap import install

    monkeypatch.setitem(sys.modules, "boltz.data.parse.csv", object())
    with pytest.raises(RuntimeError, match="fresh interpreter"):
        install(tmp_path)


def test_waste_proof_checks_actual_loaded_source(monkeypatch, tmp_path):
    import importlib.util
    import types

    from boltz.upstream.bootstrap import _Loader

    stock = tmp_path / "reference"
    relative = "boltz/model/layers/transition.py"
    original = stock / relative
    original.parent.mkdir(parents=True)
    original.write_text("# reviewed original body\n")
    stub = tmp_path / "boltz_waste_levers.py"
    stub.write_text(
        f"PINNED_SHA256 = {{{relative!r}: {source_contract.digest(original)!r}}}\n"
    )
    loader = _Loader("boltz_waste_levers", str(stub), stock)
    spec = importlib.util.spec_from_loader("boltz_waste_levers", loader)
    provider = importlib.util.module_from_spec(spec)
    loader.exec_module(provider)
    layer = types.ModuleType("boltz.model.layers.transition")
    layer.__file__ = str(original)
    monkeypatch.setitem(sys.modules, layer.__name__, layer)
    provider._check_pin()
    original.write_text("# changed numerical body\n")
    with pytest.raises(RuntimeError, match="source mismatch"):
        provider._check_pin()


def test_affinity_child_commands_keep_reference_bootstrap(tmp_path):
    import importlib.util

    from boltz.upstream.bootstrap import _Loader

    stub = tmp_path / "affinity_leg.py"
    stub.write_text(
        'def command(path, python="python"):\n'
        '    return [python, "-s", "-m", "boltz2_opt.affinity_leg", path]\n'
        'def server_command(python="python"):\n'
        '    return [python, "-s", "-m", "boltz2_opt.affinity_leg", "--serve"]\n'
    )
    loader = _Loader("boltz2_opt.affinity_leg", str(stub), tmp_path)
    spec = importlib.util.spec_from_loader("boltz2_opt.affinity_leg", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    prefix = [
        "custom-python",
        "-s",
        "-m",
        "boltz.upstream.worker_launch",
        "--reference-affinity",
    ]
    assert module.command("request.json", python="custom-python") == [
        *prefix,
        "request.json",
    ]
    assert module.server_command(python="custom-python") == [*prefix, "--serve"]


def test_internal_affinity_entrypoint_forwards_arguments(monkeypatch):
    import types

    from boltz.upstream import runtime, worker_launch

    calls = []
    monkeypatch.setattr(runtime, "configure", lambda **kw: calls.append(kw))
    package = types.ModuleType("boltz2_opt")
    package.__path__ = []
    affinity = types.ModuleType("boltz2_opt.affinity_leg")
    affinity.main = lambda argv: calls.append(argv) or 3
    monkeypatch.setitem(sys.modules, "boltz2_opt", package)
    monkeypatch.setitem(sys.modules, "boltz2_opt.affinity_leg", affinity)
    assert worker_launch.main(["--reference-affinity", "--serve"]) == 3
    assert calls == [{"overlay": True}, ["--serve"]]


def test_engine_and_numerical_sources_are_installed_together(monkeypatch):
    monkeypatch.setenv("BOLTZ_ANTHROPIC_ROOT", "/missing/external-checkout")
    root, numerical, detail = source_contract.prepare()
    assert root.is_relative_to(Path(source_contract.__file__).parents[1])
    assert numerical.is_relative_to(root.parent)
    assert detail["integrated_engine"] is True
    assert detail["source_contract_sha256"] == source_contract.digest(
        source_contract.CONTRACT_PATH
    )
    assert not list(root.rglob("*.whl"))
    for relative, wanted in source_contract.contract()["stock_files"].items():
        assert source_contract.digest(numerical / relative) == wanted


def test_original_profile_parser_and_numerics_have_not_changed():
    c = source_contract.contract()
    package = Path(source_contract.__file__).resolve().parents[2] / "boltz2_opt"
    import ast
    import hashlib

    parser_source = (package / "cli.py").read_text()
    expected = c["upstream_cli_functions"]
    actual = {
        node.name: hashlib.sha256(
            ast.get_source_segment(parser_source, node).encode()
        ).hexdigest()
        for node in ast.parse(parser_source).body
        if isinstance(node, ast.FunctionDef) and node.name in expected
    }
    assert actual == expected
    for name in ("modes.py", "settings.py", "report.py"):
        assert (
            source_contract.digest(package / name)
            == c["upstream_engine_files"]["opt/boltz2_opt/" + name]
        )


def test_plain_import_leaves_optimizations_off():
    program = """
import sys
import boltz
import boltz2_opt
assert 'torch' not in sys.modules
assert 'opt_core' not in sys.modules
assert boltz2_opt.status()['active'] is False
assert not any(type(x).__name__ == '_CoreFinder' for x in sys.meta_path)
"""
    subprocess.run([sys.executable, "-c", program], check=True)


def test_native_engine_cli_reaches_integrated_entry(monkeypatch):
    from boltz.upstream import __main__ as integrated
    from boltz2_opt import __main__ as native

    called = []
    monkeypatch.setattr(integrated, "main", lambda argv: called.append(argv) or 3)
    assert native.main(["pred", "--mode", "exact"]) == 3
    assert called == [["pred", "--mode", "exact"]]


def test_prepare_uses_no_reference_archive(monkeypatch):
    import zipfile

    def no_archive(*args, **kwargs):
        raise AssertionError("Installed inference must not extract a reference wheel")

    monkeypatch.setattr(zipfile, "ZipFile", no_archive)
    assert source_contract.prepare()[2]["integrated_engine"] is True


def test_guidance_reference_is_scoped_to_engine_process():
    program = """
import importlib.util, pathlib, sys
root = pathlib.Path(sys.argv[1])
if sys.argv[2] == 'engine':
 from boltz.upstream.bootstrap import install
 install(root)
spec = importlib.util.find_spec('boltz.model.potentials.potentials')
reference = root / 'boltz/model/potentials/potentials.py'
assert (pathlib.Path(spec.origin) == reference) == (sys.argv[2] == 'engine'), spec.origin
assert 'torch' not in sys.modules
"""
    reference = source_contract.engine_root().parent / "reference"
    for mode in ("native", "engine"):
        subprocess.run(
            [sys.executable, "-c", program, str(reference), mode], check=True
        )


def test_reference_constraint_features_keep_interchain_connections():
    program = """
import numpy as np
from types import SimpleNamespace
from boltz.upstream.bootstrap import install
from boltz.upstream.contract import engine_root

install(engine_root().parent / "reference")
from boltz.data import const
from boltz.data.feature import featurizerv2
from boltz.data.types import BondV2, Chain

chains = np.zeros(2, dtype=Chain)
chains["entity_id"] = [0, 1]
covalent = const.bond_type_ids["COVALENT"]
bonds = np.array([
    (0, 0, 0, 1, 0, 1, covalent),
    (0, 1, 0, 2, 0, 2, covalent),
], dtype=BondV2)
data = SimpleNamespace(structure=SimpleNamespace(chains=chains, bonds=bonds))
result = featurizerv2.process_chain_feature_constraints(data, ref_element=None)
assert result["connected_atom_index"].tolist() == [[0], [2]], result
assert result["connected_chain_index"].tolist() == [[0], [1]], result
assert "connected_atom_lower_bounds" not in result, result
assert featurizerv2.process_residue_constraint_features.__module__ == (
    "boltz.upstream._reference_features"
)
"""
    subprocess.run([sys.executable, "-c", program], check=True)


def test_engine_keeps_legacy_token_bonds_by_default():
    program = """
from types import SimpleNamespace
import numpy as np
from boltz.upstream.bootstrap import install
from boltz.upstream.contract import engine_root

install(engine_root().parent / "reference")
from boltz.data.feature.featurizerv2 import process_token_features
from boltz.data.types import Chain, TokenBondV2, TokenV2, Tokenized

data = Tokenized(
    tokens=np.zeros(1, dtype=TokenV2),
    bonds=np.array([(0, 0, 2)], dtype=TokenBondV2),
    structure=SimpleNamespace(chains=np.zeros(0, dtype=Chain)),
    msa={},
)
for options, expected in [({}, 2), ({"corrected_token_bonds": True}, 0)]:
    result = process_token_features(
        data, np.random.default_rng(7),
        inference_pocket_constraints=None, inference_contact_constraints=None,
        **options,
    )
    assert result["type_bonds"].item() == expected
    assert result["token_bonds"].item() == bool(expected)
"""
    subprocess.run([sys.executable, "-c", program], check=True)


def test_reference_affinity_filter_accepts_only_prepared_affinity_inputs(tmp_path):
    program = """
from pathlib import Path
import sys
from types import SimpleNamespace
import click
from boltz.upstream.bootstrap import install
from boltz.upstream.contract import engine_root

install(engine_root().parent / "reference")
from boltz.main import filter_inputs_affinity
from boltz.data.types import Manifest

output = Path(sys.argv[1])
structure = SimpleNamespace(id="structure", affinity=None)
affinity = SimpleNamespace(id="ligand", affinity=SimpleNamespace(output_id=None))
manifest = Manifest([structure, affinity])
try:
    filter_inputs_affinity(manifest, output)
except click.ClickException as error:
    assert "pre_affinity_" in str(error), error
else:
    raise AssertionError("missing affinity structure accepted")
folder = output / "predictions" / "ligand"
folder.mkdir(parents=True)
(folder / "pre_affinity_ligand.npz").touch()
assert filter_inputs_affinity(manifest, output).records == [affinity]
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True)


def test_writer_overlap_retains_community_confidence_fields(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import torch

    from boltz.model.layers.structure_checks import CHECK_KEYS
    from boltz2_opt import writer

    monkeypatch.setattr(writer, "_Q", SimpleNamespace(put=lambda _: None))
    monkeypatch.setattr(writer, "_PENDING", {})
    monkeypatch.setattr(writer, "_INFLIGHT", [])
    monkeypatch.setattr(writer, "_SEQ", [0])
    monkeypatch.setattr(writer, "STATE", dict(writer.STATE))
    destination = SimpleNamespace(
        data_dir=tmp_path,
        output_dir=tmp_path,
        output_format="mmcif",
        boltz2=True,
        write_embeddings=False,
    )
    metrics = ("complex_pae", "complex_ipae", "chains_pae", "pair_chains_pae")
    prediction = {
        name: torch.arange(2)
        for name in (*metrics, *(f"{key}_unweighted" for key in metrics), *CHECK_KEYS)
    }
    job = writer.submit(
        destination, prediction, {"record": [SimpleNamespace(id="item")]}
    )
    for name, value in prediction.items():
        torch.testing.assert_close(job["host"][name], value)


def test_off_route_retains_successful_affinity_candidates(tmp_path):
    # The engine patches writer callbacks only in its off subprocess.
    program = """
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import torch
from boltz.upstream.bootstrap import install
from boltz.upstream.contract import engine_root
from boltz.upstream.stock_pred import stock_failures, track_failures

install(engine_root().parent / "reference")
import boltz.main as cli
from boltz.data.write.writer import PredictionError

root = Path(sys.argv[1])
track_failures(cli, root, PredictionError)
output = root / "predictions"
model = NS(device=torch.device("cpu"))
trainer = NS(strategy=NS(reduce=lambda value, **kwargs: value))
affinity = NS(output_id=None)
mixed = cli.Manifest([
    NS(id="structure-failed", affinity=affinity),
    NS(id="affinity-failed", affinity=affinity),
    NS(id="success", affinity=affinity),
])
for record in mixed.records:
    folder = output / record.id
    folder.mkdir(parents=True)
    (folder / f"pre_affinity_{record.id}.npz").touch()

writer = cli.BoltzWriter(root, output, output_format="mmcif", boltz2=True)
writer.write_on_batch_end(
    trainer, model, {"exception": True}, None, {"record": [mixed.records[0]]}, 0, 0,
)
writer.on_predict_epoch_end(trainer, model)
candidates = cli.filter_inputs_affinity(mixed, root)
assert [r.id for r in candidates.records] == ["affinity-failed", "success"]
writer = cli.BoltzAffinityWriter(root, output)
writer.write_on_batch_end(
    trainer, model, {"exception": True}, None, {"record": [candidates.records[0]]}, 0, 0,
)
writer.on_predict_epoch_end(trainer, model)
assert stock_failures(root, "structure") == {"structure-failed"}
assert stock_failures(root, "affinity") == {"affinity-failed"}
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True)


@pytest.mark.parametrize("has_extra_summaries", [True, False])
def test_predict_step_accepts_original_sharded_confidence_fields(has_extra_summaries):
    import torch

    from boltz.model.models.boltz2 import Boltz2

    scores = {
        key: torch.tensor([0.4])
        for key in (
            "s",
            "z",
            "sample_atom_coords",
            "pde",
            "plddt",
            "complex_plddt",
            "complex_iplddt",
            "complex_pde",
            "complex_ipde",
            "pae",
            "ptm",
            "iptm",
            "ligand_iptm",
            "protein_iptm",
        )
    }
    scores["pair_chains_iptm"] = {0: {0: scores["ptm"]}}
    extra = ("complex_pae", "complex_ipae", "chains_pae", "pair_chains_pae")
    summaries = (*extra, *(f"{key}_unweighted" for key in extra))
    if has_extra_summaries:
        scores.update({key: torch.tensor([0.1]) for key in summaries})

    class Model:
        predict_args = dict(
            recycling_steps=1,
            sampling_steps=1,
            diffusion_samples=1,
            max_parallel_samples=1,
        )
        confidence_prediction = True
        affinity_prediction = False
        alpha_pae = 1.0

        def __call__(
            self,
            feats,
            recycling_steps=0,
            num_sampling_steps=None,
            multiplicity_diffusion_train=1,
            diffusion_samples=1,
            max_parallel_samples=None,
            run_confidence_sequentially=False,
        ):
            # Match the original engine Boltz2.forward signature exactly.
            assert run_confidence_sequentially
            return scores

    mask = torch.tensor([[True]])
    result = Boltz2.predict_step(
        Model(), {"atom_pad_mask": mask, "token_pad_mask": mask}, 0
    )
    torch.testing.assert_close(result["confidence_score"], torch.tensor([0.4]))
    assert "pair_chains_ipsae" not in result
    assert "pair_chains_ipsae_directional" not in result
    assert result["pair_chains_iptm"] == scores["pair_chains_iptm"]
    assert set(summaries).intersection(result) == (
        set(summaries) if has_extra_summaries else set()
    )


@pytest.mark.parametrize(
    "existing", ["boltz_results_item", "by_seed", "_kit", "pred_worker.log"]
)
def test_engine_preserves_existing_prediction_state(tmp_path, existing):
    from boltz.upstream.output import RUN_MARKER, OutputConflict, reserve_engine_output

    old = tmp_path / existing
    old.write_bytes(b"historical result")
    with pytest.raises(OutputConflict, match=existing):
        reserve_engine_output(tmp_path, "big")
    assert old.read_bytes() == b"historical result"
    assert not (tmp_path / RUN_MARKER).exists()


def test_engine_claim_blocks_native_and_alias_reuse(tmp_path):
    import json

    from boltz.upstream.output import (
        RUN_MARKER,
        OutputConflict,
        prepare_native_output,
        reserve_engine_output,
    )

    path = tmp_path / "run"
    assert reserve_engine_output(path, "off") == path.resolve()
    marker = path / RUN_MARKER
    recorded = marker.read_bytes()
    assert json.loads(recorded) == {
        "mode": "off",
        "source_contract_sha256": source_contract.digest(source_contract.CONTRACT_PATH),
    }
    alias = tmp_path / "alias"
    alias.symlink_to(path, target_is_directory=True)
    with pytest.raises(OutputConflict, match="already has an engine run"):
        reserve_engine_output(alias, "fast")
    with pytest.raises(OutputConflict, match="belongs to a boltz2-opt run"):
        prepare_native_output(alias, "item")
    assert not (path / "boltz_results_item").exists()
    assert marker.read_bytes() == recorded


def test_native_output_retains_unmarked_resume_paths(tmp_path):
    from boltz.upstream.output import (
        OutputConflict,
        prepare_native_output,
        reserve_engine_output,
    )

    result = prepare_native_output(tmp_path, "item")
    data = result / "existing.json"
    data.write_bytes(b"native result")
    with pytest.raises(OutputConflict, match="already contains prediction state"):
        reserve_engine_output(tmp_path, "exact")
    assert data.read_bytes() == b"native result"
    assert prepare_native_output(tmp_path, "item") == result


def test_concurrent_engine_claims_have_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from boltz.upstream.output import OutputConflict, reserve_engine_output

    ready = Barrier(2)

    def try_claim(mode):
        ready.wait()
        try:
            reserve_engine_output(tmp_path, mode)
        except OutputConflict:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as threads:
        assert sum(threads.map(try_claim, ("exact", "big"))) == 1


def test_worker_named_failure_takes_precedence_over_present_outputs():
    from boltz2_opt.skipped import units

    accounting = units(
        [{"name": "failed"}, {"name": "complete"}],
        [2],
        {},
        missing=lambda *_: None,
        failed={("failed", 2): "structure batch skipped"},
    )
    assert accounting["ok"] == 1
    assert accounting["failed_units"] == [
        {"name": "failed", "seed": 2, "reason": "structure batch skipped"}
    ]


def test_native_rechecks_a_claim_made_during_directory_setup(monkeypatch, tmp_path):
    from boltz.upstream.output import (
        RUN_MARKER,
        OutputConflict,
        prepare_native_output,
        reserve_engine_output,
    )

    result = tmp_path / "boltz_results_item"
    mkdir = Path.mkdir

    def claim_then_create(path, *args, **kwargs):
        if path == result:
            reserve_engine_output(tmp_path, "off")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", claim_then_create)
    with pytest.raises(OutputConflict, match="belongs to a boltz2-opt run"):
        prepare_native_output(tmp_path, "item")
    assert not result.exists()
    assert (tmp_path / RUN_MARKER).is_file()
