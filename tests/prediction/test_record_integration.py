"""CPU execution of parsed inputs, real small models, loaders and writers.

These random-weight models test RNG ownership, not scientific accuracy. No model
weights, CCD downloads, MSA requests or accelerator inference are used.
"""

import json
import pickle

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
from boltz.prediction.seeding import EMBEDDING_SEED, configuration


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


def parsed_inputs(root, *, boltz2, names=("first", "second", "renamed"), ligand=False):
    ccd, mols = synthetic_assets(root)
    msa = root / "input.a3m"
    msa.write_text(">query\nAAA\n>one\nACA\n>two\nAaAA\n>three\nA-A\n>four\nAGA\n")
    paths = []
    for name in names:
        path = root / (name + ".yaml")
        text = f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: AAA\n      msa: {msa}\n"
        if ligand:
            text += "  - ligand:\n      id: L\n      smiles: CCO\nproperties:\n  - affinity:\n      binder: L\n"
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
    assert expected != numerical_outputs(tmp_path / "changed", "first")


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


@pytest.mark.parametrize("devices,known_failures", [(1, False), (2, False), (2, True)])
@pytest.mark.skipif(
    __import__("sys").platform == "win32", reason="CPU fork distributed probe"
)
def test_staged_real_models_publish_only_after_ranks_join_and_resume(
    tmp_path, devices, known_failures
):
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
