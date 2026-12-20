"""CPU execution of parsed inputs, real small models, loaders and writers.

These random-weight models test RNG ownership, not scientific accuracy. No model
weights, CCD downloads, MSA requests or accelerator inference are used.
"""

import json
import pickle
import random
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import pytest
from pytorch_lightning import Trainer
from rdkit import Chem
import torch

from boltz.data import const
from boltz.data.module.inference import BoltzInferenceDataModule
from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest, Record
from boltz.data.write.writer import BoltzAffinityWriter, BoltzWriter
from boltz.main import process_inputs
from boltz.model.models.boltz1 import Boltz1
from boltz.model.models.boltz2 import Boltz2
from boltz.model.modules.utils import center_random_augmentation
from boltz.prediction.seeding import EMBEDDING_SEED, configuration


# Aromatic ligand from test_inference_smoke.py::test_predict_affinity.
TYROSINE_SMILES = "N[C@@H](Cc1ccc(O)cc1)C(=O)O"


def synthetic_assets(root):
    """Named ALA chemistry, with a fixed nondegenerate conformer."""
    root.mkdir(parents=True, exist_ok=True)
    mol = Chem.MolFromSmiles("CC(N)C(=O)O")
    names = ["CB", "CA", "N", "C", "O", "OXT"]
    positions = [
        (1.9, -0.7, -1.2),
        (1.45, 0, 0),
        (0, 0, 0),
        (2, 1.4, 0),
        (1.2, 2.4, 0),
        (3, 1.5, 0.5),
    ]
    conf = Chem.Conformer(len(names))
    for index, (atom, name, xyz) in enumerate(zip(mol.GetAtoms(), names, positions)):
        atom.SetProp("name", name)
        atom.SetProp("leaving_atom", "1" if name == "OXT" else "0")
        conf.SetAtomPosition(index, xyz)
    mol.AddConformer(conf)
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    mol_dir = root / "mols"
    mol_dir.mkdir(exist_ok=True)
    for name in const.canonical_tokens:
        with (mol_dir / f"{name}.pkl").open("wb") as stream:
            pickle.dump(mol, stream)
    ccd = root / "ccd.pkl"
    with ccd.open("wb") as stream:
        pickle.dump({"ALA": mol}, stream)
    return ccd, mol_dir


def parsed_inputs(
    root, *, boltz2, names=("first", "second", "renamed"), ligand=False,
    extra_chain_record=None,
):
    ccd, mols = synthetic_assets(root)
    msa = root / "input.a3m"
    msa.write_text(">query\nAAA\n>one\nACA\n>two\nAaAA\n>three\nA-A\n>four\nAGA\n")
    paths = []
    for name in names:
        path = root / (name + ".yaml")
        text = f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: AAA\n      msa: {msa}\n"
        if ligand:
            text += f"  - ligand:\n      id: L\n      smiles: '{TYROSINE_SMILES}'\nproperties:\n  - affinity:\n      binder: L\n"
        if name == extra_chain_record:
            text += f"  - protein:\n      id: Other\n      sequence: AAA\n      msa: {msa}\n"
        path.write_text(text)
        paths.append(path)
    output = root / "prepared"
    process_inputs(
        data=paths,
        out_dir=output,
        ccd_path=ccd,
        mol_dir=mols,
        msa_server_url="unused",
        msa_pairing_strategy="greedy",
        boltz2=boltz2,
        embedding_seed=EMBEDDING_SEED,
    )
    manifest = Manifest(
        [
            Record.load(output / "processed" / "records" / (name + ".json"))
            for name in names
        ]
    )
    return output, mols, manifest


def small_model(boltz2, policy, *, affinity=False):
    pair = dict(
        num_blocks=1,
        num_heads=1,
        dropout=0.0,
        pairwise_head_width=4,
        pairwise_num_heads=1,
    )
    kwargs = dict(
        atom_s=8,
        atom_z=8,
        token_s=8,
        token_z=8,
        num_bins=64,
        atom_feature_dim=388 if boltz2 else 389,
        training_args={},
        validation_args={},
        diffusion_loss_args={},
        embedder_args=dict(atom_encoder_depth=1, atom_encoder_heads=1),
        msa_args=dict(
            msa_s=8,
            msa_blocks=1,
            msa_dropout=0.0,
            z_dropout=0.0,
            pairwise_head_width=4,
            pairwise_num_heads=1,
            subsample_msa=True,
            num_subsampled_msa=2,
        ),
        pairformer_args=pair,
        score_model_args=dict(
            sigma_data=1.0,
            dim_fourier=8,
            atom_encoder_depth=1,
            atom_encoder_heads=1,
            token_transformer_depth=1,
            token_transformer_heads=1,
            atom_decoder_depth=1,
            atom_decoder_heads=1,
            conditioning_transition_layers=1,
        ),
        diffusion_process_args=dict(
            sigma_data=1.0,
            sigma_min=0.1,
            sigma_max=1.0,
            num_sampling_steps=2,
            gamma_0=0.2,
            gamma_min=0.5,
            alignment_reverse_diff=False,
        ),
        confidence_prediction=True,
        alpha_pae=1.0,
        confidence_model_args=dict(pairformer_args=pair, confidence_args={}),
        predict_args=dict(
            recycling_steps=1,
            sampling_steps=2,
            diffusion_samples=2,
            max_parallel_samples=1,
            record_seed=policy,
            write_full_pae=True,
            write_full_pde=True,
        ),
    )
    if boltz2:
        kwargs["validate_structure"] = False
        if affinity:
            kwargs["affinity_prediction"] = True
            kwargs["affinity_model_args"] = dict(
                pairformer_args=dict(
                    num_blocks=1,
                    dropout=0.0,
                    pairwise_head_width=4,
                    pairwise_num_heads=1,
                ),
                transformer_args=dict(
                    token_s=8, num_blocks=1, num_heads=1, activation_checkpointing=False
                ),
            )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(714)
        model = (Boltz2 if boltz2 else Boltz1)(**kwargs)
        # Activate zero-initialized output heads so upstream RNG mistakes can
        # reach coordinates/confidence, rather than testing only initial noise.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(std=0.03)
    return model.eval()


def data_module(prepared, mols, records, policy, *, boltz2, workers=0, affinity=False):
    kwargs = dict(
        manifest=Manifest(records),
        target_dir=prepared / ("predictions" if affinity else "processed/structures"),
        msa_dir=prepared / "processed/msa",
        constraints_dir=prepared / "processed/constraints",
        num_workers=workers,
        record_seed=policy,
        pin_memory=False,
    )
    if boltz2:
        data = Boltz2InferenceDataModule(
            **kwargs,
            mol_dir=mols,
            extra_mols_dir=prepared / "processed/mols",
            template_dir=prepared / "processed/templates",
            affinity=affinity,
        )
    else:
        data = BoltzInferenceDataModule(**kwargs)
    if workers:
        original = data.predict_dataloader

        def loader():
            result = original()
            result.timeout = 30
            return result

        data.predict_dataloader = loader
    return data


def predict(model, data, output, *, boltz2, affinity=False, devices=1, context=None):
    from pytorch_lightning.strategies import DDPStrategy

    writer = (
        BoltzAffinityWriter(data.target_dir, output, record_context=context)
        if affinity
        else BoltzWriter(data.target_dir, output, boltz2=boltz2, record_context=context)
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=devices,
        callbacks=[writer],
        strategy=DDPStrategy(start_method="fork", process_group_backend="gloo")
        if devices > 1
        else "auto",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.predict(model, datamodule=data, return_predictions=False)


def numerical_outputs(output, name):
    result = {}
    for path in sorted((output / name).iterdir()):
        suffix = path.stem
        if suffix.endswith("_" + name):
            suffix = suffix[: -len(name)] + "<record>"
        else:
            suffix = suffix.replace(name + "_model_", "<record>_model_")
        suffix += path.suffix
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=True) as arrays:
                result[suffix] = {key: value.copy() for key, value in arrays.items()}
        elif path.suffix == ".json":
            result[suffix] = json.loads(path.read_text())
        elif path.suffix == ".cif":
            # Record labels are transport metadata; compare actual atom rows.
            result[suffix] = [
                line
                for line in path.read_text().splitlines()
                if line.startswith(("ATOM", "HETATM"))
            ]
    return result


def assert_outputs_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        if key.endswith(".npz"):
            assert left[key].keys() == right[key].keys()
            for field in left[key]:
                np.testing.assert_array_equal(
                    left[key][field], right[key][field], err_msg=key + ":" + field
                )
        else:
            assert left[key] == right[key], key


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("boltz2", [False, True])
def test_real_model_solo_folder_order_rename_and_reentry(tmp_path, boltz2):
    prepared, mols, manifest = parsed_inputs(tmp_path, boltz2=boltz2)
    policy = configuration(123, 1)
    model = small_model(boltz2, policy)
    predict(
        model,
        data_module(prepared, mols, manifest.records[:1], policy, boltz2=boltz2),
        tmp_path / "solo",
        boltz2=boltz2,
    )
    # Reenter the SAME model after arbitrary external draws and changed order.
    torch.rand(79)
    predict(
        model,
        data_module(prepared, mols, manifest.records[::-1], policy, boltz2=boltz2),
        tmp_path / "folder",
        boltz2=boltz2,
    )
    expected = numerical_outputs(tmp_path / "solo", "first")
    for name in ("first", "second", "renamed"):
        assert_outputs_equal(expected, numerical_outputs(tmp_path / "folder", name))
    model.predict_args["record_seed"] = configuration(124, 1)
    predict(
        model,
        data_module(
            prepared,
            mols,
            manifest.records[:1],
            model.predict_args["record_seed"],
            boltz2=boltz2,
        ),
        tmp_path / "changed",
        boltz2=boltz2,
    )
    changed = numerical_outputs(tmp_path / "changed", "first")
    pae = "pae_<record>_model_0.npz"
    assert not np.array_equal(expected[pae]["pae"], changed[pae]["pae"])


@pytest.mark.parametrize("boltz2", [False, True])
def test_direct_policy_agreement_and_later_legacy_calls(tmp_path, boltz2):
    from boltz.prediction.seeding import BATCH_KEY

    prepared, mols, manifest = parsed_inputs(tmp_path, boltz2=boltz2, names=("a",))
    policy = configuration(4, 1)
    batch = next(
        iter(
            data_module(
                prepared, mols, manifest.records, policy, boltz2=boltz2
            ).predict_dataloader()
        )
    )
    model = small_model(boltz2, policy)
    with torch.inference_mode():
        first = model.predict_step(batch, 0)
        model.predict_args["record_seed"] = configuration(5, 1)
        with pytest.raises(ValueError, match="do not match"):
            model.predict_step(batch, 0)
        model.predict_args.pop("record_seed")
        with pytest.raises(ValueError, match="matching model"):
            model.predict_step(batch, 0)
        batch.pop(BATCH_KEY)
        # This is the same model instance; no first-input snapshot survives.
        state = torch.get_rng_state()
        legacy_one = model.predict_step(batch, 0)
        assert not torch.equal(state, torch.get_rng_state())
        legacy_two = model.predict_step(batch, 0)
    assert (
        not first["exception"]
        and not legacy_one["exception"]
        and not legacy_two["exception"]
    )
    assert not torch.equal(legacy_one["coords"], legacy_two["coords"])


def _host_rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _assert_host_rng_state(expected):
    actual = _host_rng_state()
    assert actual[0] == expected[0]
    np.testing.assert_equal(actual[1], expected[1])
    assert torch.equal(actual[2], expected[2])


@pytest.mark.parametrize("boltz2", [False, True])
def test_real_dataset_scope_restores_rngs_and_threads(tmp_path, boltz2, monkeypatch):
    prepared, mols, manifest = parsed_inputs(
        tmp_path, boltz2=boltz2, names=("first", "second")
    )
    policy = configuration(18, 2)
    dataset = (
        data_module(prepared, mols, manifest.records, policy, boltz2=boltz2)
        .predict_dataloader()
        .dataset
    )
    original = dataset.featurizer.process
    coords = torch.linspace(-32, 16, 300_000).reshape(1, 100_000, 3)
    mask = torch.ones(1, 100_000)
    observations = []
    injected_failure = False

    def observe(*args, **kwargs):
        observations.append(
            (
                torch.get_num_threads(),
                (random.random(), np.random.random(), torch.rand(()).item()),
                center_random_augmentation(coords, mask),
            )
        )
        features = original(*args, **kwargs)
        if injected_failure:
            raise RuntimeError("intentional error after real featurization")
        return features

    monkeypatch.setattr(dataset.featurizer, "process", observe)
    torch.set_num_threads(2)
    try:
        before = _host_rng_state()
        first = {index: dataset[index]["ref_pos"] for index in (0, 1)}
        _assert_host_rng_state(before)
        assert torch.get_num_threads() == 2
        random.random()
        np.random.random()
        torch.rand(11)
        before = _host_rng_state()
        second = {index: dataset[index]["ref_pos"] for index in (1, 0)}
        _assert_host_rng_state(before)
        assert torch.get_num_threads() == 2
        for index in first:
            assert torch.equal(first[index], second[index])
        for left, right in zip(observations[:2], observations[2:][::-1], strict=True):
            assert left[:2] == right[:2] and left[0] == 1
            assert torch.equal(left[2], right[2])

        dataset.record_seed = configuration(19, 2)
        assert not torch.equal(first[0], dataset[0]["ref_pos"])
        _assert_host_rng_state(before)
        injected_failure = True
        with pytest.raises(
            RuntimeError, match="intentional error after real featurization"
        ):
            dataset[0]
        assert observations[-1][0] == 1
        _assert_host_rng_state(before)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(1)


@pytest.mark.parametrize("boltz2", [False, True])
def test_real_legacy_wrappers_preserve_outputs_and_draws(tmp_path, boltz2):
    prepared, mols, manifest = parsed_inputs(tmp_path, boltz2=boltz2, names=("a",))
    loader = data_module(
        prepared, mols, manifest.records, None, boltz2=boltz2
    ).predict_dataloader()
    dataset = loader.dataset
    model = small_model(boltz2, None)
    del model.predict_args["record_seed"]

    def compare(wrapped, unwrapped):
        python_state, numpy_state, torch_state = _host_rng_state()
        wrapped_output = wrapped()
        after = _host_rng_state()
        assert not torch.equal(after[2], torch_state)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        direct_output = unwrapped()
        _assert_host_rng_state(after)
        if "record" in wrapped_output:
            assert wrapped_output.pop("record") == direct_output.pop("record")
        assert wrapped_output.keys() == direct_output.keys()
        torch.testing.assert_close(
            wrapped_output, direct_output, rtol=0, atol=0, equal_nan=True
        )

    compare(lambda: dataset[0], lambda: dataset.__getitem__.__wrapped__(dataset, 0))
    batch = next(iter(loader))
    with torch.inference_mode():
        compare(
            lambda: model.predict_step(batch, 0),
            lambda: model.predict_step.__wrapped__(model, batch, 0),
        )


@pytest.mark.parametrize("boltz2", [False, True])
def test_real_features_and_model_are_independent_of_workers(tmp_path, boltz2):
    prepared, mols, manifest = parsed_inputs(tmp_path, boltz2=boltz2)
    policy = configuration(18, 1)
    model = small_model(boltz2, policy)
    reference = None
    for workers in (0, 1, 2):
        data = data_module(
            prepared,
            mols,
            manifest.records[::-1],
            policy,
            boltz2=boltz2,
            workers=workers,
        )
        loader = data.predict_dataloader()
        if workers:
            loader.multiprocessing_context = "spawn"
        batches = list(loader)
        current = [
            {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
            for batch in batches
        ]
        if reference is None:
            reference = current
        else:
            for expected, actual in zip(reference, current):
                assert expected.keys() == actual.keys()
                for name in expected:
                    torch.testing.assert_close(
                        expected[name],
                        actual[name],
                        rtol=0,
                        atol=0,
                        equal_nan=True,
                        msg=name,
                    )
        destination = tmp_path / f"workers-{workers}"
        predict(model, data, destination, boltz2=boltz2)
        if workers:
            for record in manifest.records:
                assert_outputs_equal(
                    numerical_outputs(tmp_path / "workers-0", record.id),
                    numerical_outputs(destination, record.id),
                )


def test_real_affinity_has_its_own_reentrant_record_stream(tmp_path):
    prepared, mols, manifest = parsed_inputs(tmp_path, boltz2=True, ligand=True)
    structure_policy = configuration(23, 1)
    structure_model = small_model(True, structure_policy)
    predict(
        structure_model,
        data_module(prepared, mols, manifest.records, structure_policy, boltz2=True),
        prepared / "predictions",
        boltz2=True,
    )
    affinity_policy = configuration(23, 1, "affinity")
    model = small_model(True, affinity_policy, affinity=True)
    for workers, records in ((0, manifest.records[:1]), (2, manifest.records[::-1])):
        destination = tmp_path / f"affinity-{workers}"
        data = data_module(
            prepared,
            mols,
            records,
            affinity_policy,
            boltz2=True,
            workers=workers,
            affinity=True,
        )
        predict(model, data, destination, boltz2=True, affinity=True)
    expected = numerical_outputs(tmp_path / "affinity-0", "first")
    assert expected["affinity_<record>.json"]["affinity_pred_value"] is not None
    for record in manifest.records:
        assert_outputs_equal(
            expected, numerical_outputs(tmp_path / "affinity-2", record.id)
        )


def run_owned_distributed(module, target, *args, unset_omp=False):
    """Bound a fork-DDP probe and clean every process in its owned group."""
    code = (
        "from importlib import import_module; import sys; "
        "getattr(import_module(sys.argv[1]), sys.argv[2])(*sys.argv[3:])"
    )
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPATH": str(Path(__file__).parents[1])
        + os.pathsep
        + os.environ.get("PYTHONPATH", ""),
    }
    if unset_omp:
        env.pop("OMP_NUM_THREADS", None)
    process = subprocess.Popen(
        [sys.executable, "-c", code, module, target, *map(str, args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=90)
        return process.returncode, output
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"owned distributed probe {target} timed out: {error.output}")
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate(timeout=10)


@pytest.mark.parametrize("devices,known_failures", [(1, False), (2, False), (2, True)])
@pytest.mark.skipif(sys.platform == "win32", reason="CPU fork distributed probe")
def test_staged_real_models_publish_only_after_ranks_join_and_resume(
    tmp_path, devices, known_failures
):
    if devices == 1:
        _exercise_staged_models(tmp_path, devices, known_failures)
    else:
        status, output = run_owned_distributed(
            __name__, "_staged_distributed_case", tmp_path, int(known_failures)
        )
        assert status == 0, output


def _staged_distributed_case(root, known_failures):
    torch.set_num_threads(1)
    _exercise_staged_models(Path(root), 2, bool(int(known_failures)))


def _exercise_staged_models(tmp_path, devices, known_failures):
    from boltz.prediction.provenance import Session, runtime
    from boltz.upstream.output import record_output

    prepared, mols, manifest = parsed_inputs(
        tmp_path, boltz2=True, names=("a", "b", "c"), ligand=True
    )
    with record_output(tmp_path, "result") as root:
        session = Session(root)
        session.host_threads = 1
        session.prepared = {
            record.id: "same-scientific-input" for record in manifest.records
        }
        checkpoint = tmp_path / "random-model-identity"
        checkpoint.write_bytes(b"synthetic CPU model identity, not pretrained weights")
        policy = configuration(29, 1)
        facts = runtime("cpu", 1)
        pending, context = session.phase(
            manifest.records,
            phase="structure",
            checkpoint=checkpoint,
            settings={"record_seed": policy},
            reporting={},
            runtime_facts=facts,
        )
        model = small_model(True, policy)
        if known_failures:
            actual = model.predict_step

            def structure_step(batch, *args, **kwargs):
                if batch["record"][0].id == "a":
                    return {"exception": True}
                return actual(batch, *args, **kwargs)

            model.predict_step = structure_step
        predict(
            model,
            data_module(prepared, mols, pending.records, policy, boltz2=True),
            root / "predictions",
            boltz2=True,
            devices=devices,
            context=context,
        )
        assert not list((root / "predictions").glob("*/raw_*.npz"))
        session.collect(context)
        assert len(session.errors) == int(known_failures)
        assert len(session.eligible_structures) == 3 - int(known_failures)
        for record in manifest.records:
            assert (
                root / "predictions" / record.id / f"raw_{record.id}_model_0.npz"
            ).exists() == (not known_failures or record.id != "a")
        pending, _ = session.phase(
            manifest.records[::-1],
            phase="structure",
            checkpoint=checkpoint,
            settings={"record_seed": policy},
            reporting={},
            runtime_facts=facts,
        )
        assert [r.id for r in pending.records] == (["a"] if known_failures else [])
        # Bind affinity to the actual selected raw structure and binder.
        affinity_policy = configuration(29, 1, "affinity")
        pending, context = session.phase(
            manifest.records,
            phase="affinity",
            checkpoint=checkpoint,
            settings={"record_seed": affinity_policy},
            reporting={},
            runtime_facts=facts,
        )
        assert [r.id for r in pending.records] == (
            ["b", "c"] if known_failures else ["a", "b", "c"]
        )
        # This loader reads canonical published structures, not private stages.
        data = data_module(
            prepared, mols, pending.records, affinity_policy, boltz2=True, affinity=True
        )
        data.target_dir = root / "predictions"
        affinity_model = small_model(True, affinity_policy, affinity=True)
        if known_failures:
            actual_affinity = affinity_model.predict_step

            def affinity_step(batch, *args, **kwargs):
                if batch["record"][0].id == "b":
                    return {"exception": True}
                return actual_affinity(batch, *args, **kwargs)

            affinity_model.predict_step = affinity_step
        predict(
            affinity_model,
            data,
            root / "predictions",
            boltz2=True,
            affinity=True,
            devices=devices,
            context=context,
        )
        session.collect(context)
        if known_failures:
            assert any("a: structure prediction failed" in e for e in session.errors)
            assert any("b: affinity prediction failed" in e for e in session.errors)
            assert (root / "predictions/c/affinity_c.json").exists()
            assert not (root / "predictions/b/affinity_b.json").exists()
            return
        assert session.errors == []
        expected = numerical_outputs(root / "predictions", "a")[
            "affinity_<record>.json"
        ]
        for record in manifest.records:
            assert (
                numerical_outputs(root / "predictions", record.id)[
                    "affinity_<record>.json"
                ]
                == expected
            )


def test_native_ipsae_heterogeneous_boltz2_batch_with_multiple_samples(tmp_path):
    prepared, mols, manifest = parsed_inputs(
        tmp_path, boltz2=True, names=("monomer", "dimer"), extra_chain_record="dimer"
    )
    model = small_model(True, None)
    model.predict_args.update(write_ipsae=True, write_full_pae=False)
    # Give each sequential sample a distinct PAE inside the polymer cutoff.
    pae_bins = iter((4, 8))

    def set_pae_bin(_module, _inputs, logits):
        selected = next(pae_bins)
        logits = torch.full_like(logits, -100.0)
        logits[..., selected] = 0.0
        return logits

    pae_head = model.confidence_module.confidence_heads.to_pae_logits
    handle = pae_head.register_forward_hook(set_pae_bin)
    data = data_module(prepared, mols, manifest.records, None, boltz2=True)
    data.batch_size = 2
    output = tmp_path / "batched"
    captured = []
    original = model.predict_step

    def capture(batch, *args, **kwargs):
        result = original(batch, *args, **kwargs)
        # Force a different rank permutation for each record.
        result["confidence_score"] = torch.tensor([0.8, 0.7, 0.6, 0.9])
        captured.append(result)
        return result

    model.predict_step = capture
    try:
        predict(model, data, output, boltz2=True)
    finally:
        handle.remove()
    assert len(captured) == 1
    prediction = captured[0]
    assert "pae" not in prediction
    assert prediction["coords"].shape[0] == 4
    score = prediction["pair_chains_ipsae_directional"][0][1]
    assert score[:2].isnan().all()
    assert score[2] > score[3] > 0

    sample_orders = ((0, 1), (1, 0))
    for record_idx, record in enumerate(manifest.records):
        path = output / record.id
        assert not list(path.glob("pae_*.npz"))
        start = 2 * record_idx
        for rank, sample in enumerate(sample_orders[record_idx]):
            summary = json.loads(
                (path / f"confidence_{record.id}_model_{rank}.json").read_text()
            )
            expected_ids = {"0": "A", "1": "Other"} if record_idx else {"0": "A"}
            assert summary["chain_ids"] == expected_ids
            assert summary["confidence_score"] == prediction["confidence_score"][start + sample]
            for key in ("pair_chains_ipsae", "pair_chains_ipsae_directional"):
                values = summary[key]
                assert values["0"]["0"] is values["1"]["1"] is None
                expected = prediction[key][0][1][start + sample].item() if record_idx else None
                assert values["0"]["1"] == expected
