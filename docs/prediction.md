# Prediction

Once `boltz` is installed, you can run predictions with:

`boltz predict <INPUT_PATH> [OPTIONS]`

* `<INPUT_PATH>` can be either a single .yaml or .fasta file (YAML is preferred; FASTA is deprecated), or a directory, in which case predictions will be run on all `.yaml` and `.fasta` files inside.
* If you include `--use_msa_server`, the MSA will be generated automatically via the mmseqs2 server. Without this flag, you must provide a pre-computed MSA.
* If you include `--use_potentials`, Boltz will apply inference-time potentials to improve the physical plausibility of the predicted poses.
* With the default `legacy` seed policy, Boltz tries to use cached preprocessed files and existing predictions. `--override` replaces predictions; use a fresh directory when changing inputs or preparation settings.

## Reproducible individual inputs

Native Boltz-1 and Boltz-2 support an opt-in policy:

```sh
boltz predict inputs/ --seed 123 --seed_policy record-v1 --batch_size 1
```

`record-v1` gives each input the same scoped feature and model RNG streams
alone or in a folder, under a different outer filename, in a different folder
order, with zero or multiple loader workers, and on subsequent prediction
calls. Boltz-2 affinity has a separate stream. The policy requires an explicit integer seed in 0..4294967295
and batch size one. It intentionally changes historical solo outputs. The default
`legacy` behavior and experimental `boltz2-opt` behavior are preserved.

Equality assumes the same input assembly, MSA/templates/chemistry, checkpoint,
inference settings, predictor source, numerical runtime, backend and precision.
CPU regression tests use parsed synthetic inputs and small real random-weight
models; they establish RNG ownership, not scientific accuracy. This is not a
promise of bitwise equality across hardware, nondeterministic accelerator
kernels, runtime versions, sample counts or chunk sizes. Coordinate-dependent
resampling can choose different particles if numerical inputs differ even
with identical RNG streams. Folder sorting defines traversal order, and RNG
scopes provide independence from that order.

Seeds are derived from the version, prediction seed and phase, without filenames,
record labels, worker IDs or ranks. Same-shaped inputs therefore share phase
noise. Renaming a record does not create an independent replicate. SMILES reference
conformers use a fixed preparation-version seed, independent of the prediction
seed, including the ETKDG fallback. A prediction seed sweep does not resample these
prepared conformers. Feature scopes use one CPU intra-op thread. Model scopes
use the initiating thread count, including on distributed ranks, and restore the
caller count. Set `OMP_NUM_THREADS` before launch when controlling CPU numerics;
CPU distributed runs can oversubscribe cores. Concurrent prediction scopes in
one process are unsupported.

### Strict numerical policy

Add `--numerical_policy strict-v1 --no_kernels` to a native `record-v1` run
on CPU or a single Linux CUDA device. For CUDA, set the workspace in the
launch environment before the process starts:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 boltz predict inputs/ --accelerator gpu --devices 1 \
  --seed 123 --seed_policy record-v1 --batch_size 1 --no_kernels --numerical_policy strict-v1
```

Strict mode enables Torch deterministic algorithms with errors for unsupported
operations, fills uninitialized memory, and uses deterministic cuDNN without
benchmarking. It retains native model precision and applies to structure and
Boltz-2 affinity, including guidance. Use the native CLI with flash attention,
optional denoiser caching and compiled kernels disabled. Direct model calls,
distributed prediction and the optimization engine are outside this profile.

On Linux, strict mode checks the seal of installed CUDA numerical libraries
before and after each model step and verifies mapped libraries against that
seal. When a layered filesystem reports different path and mapping identities,
a private one-page mapping of the approved library lets the kernel
compare both identities in its mapping view. This requires no extra process
capabilities. Unverifiable providers are refused. Strict mode binds each distinct
CUDA library ABI and refuses multiple real files for the same library family and ABI.

Strict receipts use the `strict-runtime-v2` scientific identity. It binds the
request, including the installed library seal, and the effective precision,
numerical controls and kernel path. The receipt retains the full mapped library
snapshot in its execution audit and verifies it against a separate hash.
Different verified snapshots can share a scientific identity. Runtime-compiled
kernels in persistent Torch or CUDA caches fall outside the installed library
seal.

Use a fresh result directory for a profile change or when moving from historical
strict receipts to `strict-runtime-v2`. Strict mode can change outputs, runtime
and memory use at the same seed.

On PR #57 source `10aef9512071f02cb1b265100046a42da5eb349f`, all 12 strict
exact comparisons passed on one Linux RTX PRO 6000 Blackwell GPU with driver
580.65.06, Python 3.11.12 and PyTorch 2.12.0+cu130. They covered guided and
ordinary Boltz-2 structure and affinity, Boltz-1 structure, folder order,
0 and 2 loader workers, renamed and identical inputs, and custom MSA subsampling.
A cold run started with empty compiler caches. A warm renamed-input run
received four hash-verified compiler cache files and matched the outputs,
settings and scientific keys. The two runs retained separately verified
execution proofs with 17 and 16 mapped libraries. The installed library seal
does not attest compiler cache files or establish that the warm run used them.

Same-process and fresh-process checks verified completed-result reuse without
model dispatch. The fresh-process check verified 60 canonical files and 7
completed receipts. A separate legacy comparison found all five artifact
files byte-identical under the reviewed equivalence between historical unset
and explicit disabled cache settings. The original gate failure remains
recorded. The final report applies to the exact source and settings above.
Its SHA-256 is `91259d77335bd8eed63d044385f4465d949c83e52c33d5907a173e359bb8dc77`.
The 2.15.3 release updates package and source-contract metadata after these
runs. Exactness across other hardware, runtimes, precision or sampling shapes
and settings remains unqualified. [PR #57 qualification report](https://github.com/Novel-Therapeutics/boltz-community/pull/57#validation-only-amendment--final-qualification-passed)

### Evaluating Boltz-2 token bonds

Existing predictions keep the legacy projection. Multiple atom bonds can map
to the same token pair, especially within a modified residue. The last row
sets the type and can mask an explicit link ([upstream #762](https://github.com/jwohlwend/boltz/issues/762)).

For feature evaluation only, pass `corrected_token_bonds=True` to
`Boltz2Featurizer.process` or `process_token_features`. There is no CLI or engine
switch. This fork adapts [ZhiyuanChen's upstream PR #763](https://github.com/jwohlwend/boltz/pull/763)
by dropping ordinary same-token bonds from both `token_bonds` and `type_bonds`.
Explicit covalent links take precedence on every pair, including the diagonal
and overlapping ligand bonds. Other inter-token bonds retain their types.
Conflicting ordinary types on an inter-token pair without an explicit link
raise `ValueError` in this mode. Check for such inputs before any rollout.
Atom, token and template bond records stay intact.

Checkpoints can use both planes, including the embedding for type zero.
Feature checks alone cannot establish prediction quality. Changing the default
requires a matched scientific evaluation. Record the policy and actual source
hashes for any such evaluation. The fork source hash changes even for the
legacy default. Preserve historical receipts and verify compatibility before
reusing results or scheduling new work.

### Receipts and interrupted runs

`record-v1` owns only `boltz_results_<input-stem>` under `--out_dir`. Distinct result
stems can share that directory. Its hidden `.boltz-record-v1` directory contains
preparation/completion receipts and private stages. An OS lock excludes overlapping
publishers for that result. Workers stage artifacts privately; the coordinator
verifies hashes and publishes canonical artifacts and receipts after worker joins.
Ready stages survive interrupted publication and can be reused without model work.
Partial and failed stages are retained. A normal explicit rerun can recompute a
matching incomplete request. This is artifact recovery, not a job scheduler or an
at-most-once computation guarantee: stop prior invocations before rerunning.

Completed results are reused only after verifying content, checkpoint, source,
settings and actual runtime identities. Checkpoint hashing can read gigabytes even
on a completed-only run, which does not load a model. Accelerator runtime checks
use a short separate process where needed to keep a future CUDA fork parent clean;
ranks attest again before prediction. A mismatch preserves the old result and
returns a failure; incompatible structures are not passed to affinity. Unrelated
compatible slots can continue. Known per-record failures are reported after the
normal structure-then-affinity phases, so successful eligible inputs still receive
affinity. Unexpected exceptions and fatal device/distributed errors remain fatal.

Ready-stage lookup is indexed once per invocation. Preparation receipts hash the
referenced molecule assets and required canonical set; adding an unrelated cached
molecule does not change the request. Source proof includes the native MSA
correction, numerical-library binaries and software versions. These runtime hashes
can also read substantial data on a completed-only invocation. Effective model
threads are compared across ranks; launcher-injected OpenMP counts and GPU host
thread counts are retained for audit rather than defining accelerator identity.

The normalized FlashPairformer tier and optional kernel packages' code and binaries
are part of the runtime proof. If a native kernel failure changes the fallback path,
`record-v1` retains the staged arrays but refuses to publish or reuse them under
the original runtime identity. Use a stable native kernel configuration in a fresh
result directory. Legacy and engine fallback behavior is unchanged.

Changed prediction settings require a separate result directory. `--override` is
rejected. Legacy runs refuse marked results; `record-v1` refuses unmarked legacy
results, even empty ones. If a crashed invocation left a genuinely empty unmarked
directory, verify the previous owner has stopped before removing it manually, or
choose a fresh result. Unsupported OS locking is refused in the new policy.

To reuse prepared inputs with changed **prediction-only** settings, create a fresh
`boltz_results_<stem>` and copy `processed/`, the resolved raw `msa/` assets, and
`.boltz-record-v1/receipts/preparation/` into the same relative locations. Create the
`.boltz-record-v1` directory first; do not copy predictions, completion receipts,
locks or private stages. Keep input and external MSA/template/CCD/molecule assets
available. Receipts verify their content; transport paths and timestamps do not
define scientific identity. For relocation of the **same request**, copy the whole
canonical result including receipts, excluding transient stages and active lock
files. Preserve the original. There is no import command.

Output format, full PAE/PDE and embeddings are reporting choices. Existing raw
artifacts remain available for downstream reporting, but an unsupported changed
reporting request is refused without repeating the model or rewriting history.
Raw prediction identity is separate from downstream scorer/objective/gate identity;
receipts do not validate an external scorer's cached scores. This CLI does not
deduplicate identical requests across output slots. Scientific workflows should
reuse compatible raw predictions across labels and keep their own proposal/search
RNG and scoring receipts.

Private stages can accumulate. Inspect them and verify canonical receipts before
manually deleting task-owned stages after all prior workers have terminated. No
automatic stage deletion or abandoned-worker reclamation is performed.

The implementation adapts Ryan Ho's per-input reproducibility contribution in
[PR #57](https://github.com/Novel-Therapeutics/boltz-community/pull/57), retaining
his original commit and RNG round-trip regression. Ho also reported
`record-v1` invariance checks on MPS and Windows CUDA at commit `62cfab5`.
On a Windows RTX 3070 Ti, he observed native guided solo-to-solo coordinate
drift and exact equality after enabling deterministic controls. Our native
Blackwell guided solo-versus-folder comparison differed in coordinates while
the observed model inputs, RNG states and reported confidence and affinity
matched. A native Blackwell solo repeat remains unverified. See the separate
[fixed-runtime strict qualification](#strict-numerical-policy).
[Ho's public test report](https://github.com/Novel-Therapeutics/boltz-community/pull/57#issuecomment-7650708989)


## Input format

Boltz takes inputs in `.yaml` format, which specifies the components of the complex.  
Below is the full schema (each section is described in detail afterward):

```yaml
sequences:
    - ENTITY_TYPE:
        id: CHAIN_ID 
        sequence: SEQUENCE      # only for protein, dna, rna
        smiles: 'SMILES'        # only for ligand, exclusive with ccd
        ccd: CCD                # only for ligand, exclusive with smiles
        msa: MSA_PATH           # only for protein
        modifications:
          - position: RES_IDX   # index of residue, starting from 1
            ccd: CCD            # CCD code of the modified residue
        cyclic: false
    - ENTITY_TYPE:
        id: [CHAIN_ID, CHAIN_ID]    # multiple ids in case of multiple identical entities
        ...
constraints:
    - bond:
        atom1: [CHAIN_ID, RES_IDX, ATOM_NAME]
        atom2: [CHAIN_ID, RES_IDX, ATOM_NAME]
    - pocket:
        binder: CHAIN_ID
        contacts: [[CHAIN_ID, RES_IDX/ATOM_NAME], [CHAIN_ID, RES_IDX/ATOM_NAME]]
        max_distance: DIST_ANGSTROM
        force: false # if force is set to true (default is false), a potential will be used to enforce the pocket constraint
    - contact:
        token1: [CHAIN_ID, RES_IDX/ATOM_NAME]
        token2: [CHAIN_ID, RES_IDX/ATOM_NAME]
        max_distance: DIST_ANGSTROM
        force: false # if force is set to true (default is false), a potential will be used to enforce the contact constraint

templates:
    - cif: CIF_PATH  # if only a path is provided, Boltz will find the best matchings
      force: true # optional, if force is set to true (default is false), a potential will be used to enforce the template
      threshold: DISTANCE_THRESHOLD # optional, controls the distance (in Angstroms) that the prediction can deviate from the template
    - cif: CIF_PATH
      chain_id: CHAIN_ID   # optional, specify which chain to find a template for
    - cif: CIF_PATH
      chain_id: [CHAIN_ID, CHAIN_ID]  # can be more than one
      template_id: [TEMPLATE_CHAIN_ID, TEMPLATE_CHAIN_ID]
    - pdb: PDB_PATH # if a pdb path is provided, Boltz will incrementally assign template chain ids based on the chain names in the PDB file (A1, A2, B1, etc)
      chain_id: [CHAIN_ID, CHAIN_ID]
      template_id: [TEMPLATE_CHAIN_ID, TEMPLATE_CHAIN_ID]
properties:
    - affinity:
        binder: CHAIN_ID

```

### Sequences and molecules

The sequences section has one entry per unique chain or molecule.
* Polymers: use `ENTITY_TYPE` equals to `protein`, `dna`, or `rna`, and provide a `sequence`.
* Ligands (non-polymers): use `ENTITY_TYPE` equals `ligand`, and provide either a `smiles` string or a `ccd` code (but not both).
* `CHAIN_ID`: unique identifier for each chain/molecule, at most 5 characters. If multiple identical entities exist, set id as a list (e.g. `[A, B]`).

For proteins:
* By default, an `msa` must be provided.
* If `--use_msa_server` is set, the MSA is auto-generated (so `msa` can be omitted).
* To use a precomputed custom MSA, set `msa: MSA_PATH` pointing to a `.a3m` file. If you have more than one protein chain, use a CSV format instead of a3m with two columns: `sequence` (protein sequence) and `key` (a unique identifier for matching rows across chains). Sequences with the same key are mutually aligned.
* To force single-sequence mode (not recommended, as it reduces accuracy), set `msa: empty`.

The `modifications` field is optional and allows specification of modified residues in polymers (`protein`, `dna`, or `rna`).  
- `position`: index of the residue (starting from 1)  
- `ccd`: CCD code of the modified residue (currently supported only for CCD ligands)  

Chirality of modified residues, such as D-amino acids (`DVA`, `DAL`, …), is only enforced with `--use_potentials`; see [Stereochemistry](#stereochemistry) below.

The `cyclic` flag indicates whether a polymer chain (not ligands) is cyclic, joined head to tail. The model receives it as positional information; no bond is added to the input. mmCIF output records the head-to-tail closing bond (C–N for proteins, O3′–P for DNA and RNA) as a covalent `_struct_conn` entry; PDB output does not.

### Constraints

`constraints` is an optional field that allows you to specify additional information about the input structure. 


* The `bond` constraint specifies covalent bonds between two atoms (`atom1` and `atom2`). It is currently only supported for CCD ligands and canonical residues, `CHAIN_ID` refers to the id of the residue set above, `RES_IDX` is the index (starting from 1) of the residue (1 for ligands), and `ATOM_NAME` is the standardized atom name (can be verified in CIF file of that component on the RCSB website).

  For Boltz-2, `--use_potentials` also applies atom-level connection guidance to explicit bonds within one chain, including links between CCD-modified residues. The new connection bounds are the sum of their covalent radii ±12.5%, an approximation because YAML does not specify bond order. Unknown elements retain the legacy 2 Å connection upper bound with a warning; inter-chain connections retain their existing treatment. Existing explicit-bond geometry bounds and output geometry checks remain in place. Additional guidance protects CCD bond and angle geometry and consecutive protein C–N links throughout the affected chain, balancing the closure force. CCD nonbonded bounds keep their original weight, since the new bond may bring those atoms closer. Repeated or reversed declarations of an internal link count once; self-links are rejected. These local constraints do not establish fold or binding-pose accuracy or guarantee valid chemistry.

* The `pocket` constraint specifies the residues associated with binding interaction, where `binder` refers to the chain binding to the pocket (which can be a molecule, protein, DNA or RNA) and `contacts` is the list of chain and residue indices (starting from 1, or atom names if the chain is a molecule) that form the binding site for the `binder`. `max_distance` specifies the maximum distance (in Angstrom, supported between 4A and 20A with 6A as default) between any atom in the `binder` and any atom in each of the `contacts` elements. If `force` is set to true, a potential will be used to enforce the pocket constraint.

* The `contact` constraint specifies a contact between two residues or atoms, where `token1` and `token2` are the identifiers of the residues or atoms (in the format `[CHAIN_ID, RES_IDX/ATOM_NAME]`). `max_distance` specifies the maximum distance (in Angstrom, supported between 4A and 20A with 6A as default) between any pair of atoms in the two elements. If `force` is set to true, a potential will be used to enforce the contact constraint. 

For native YAML inputs, `pocket` contacts and `contact` endpoints on protein, DNA and RNA chains must use integers from 1 through the number of residues in the named chain. A modified residue occupies one position. For ligands, use an existing atom name. Every referenced chain, including a pocket binder, must be declared in the input. Boltz rejects an input with an invalid reference even when `force` is false. By default this stops preprocessing. With `--skip_bad_inputs`, Boltz reports the error and skips that input.

### Templates
`templates` is optional and allows specification of structural templates for protein chains. At minimum, provide the path to a CIF or PDB file.

If a template has no polymer sequence metadata (for example, a PDB without SEQRES), Boltz warns and uses its observed residues as the template sequence. Missing residues are not reconstructed from author residue numbering. Templates with an existing full sequence retain that sequence and its unresolved positions.

Use `chain_id` to select query chains and `template_id` to select chains from
the template. PDB template chain IDs are assigned to subchains of each parent
chain, for example A1, A2, B1. When both lists are supplied, Boltz pairs their
entries in the given order. When either list is omitted, Boltz uses sequence
alignment scores to find an optimal assignment among the candidates.

With native `record-v1`, Boltz fills omitted query candidates in parsed chain
order. The parser visits entities in first-appearance order, then their chains
in input order. It fills omitted template candidates in parsed file chain order.
A list you supply keeps its order. The existing assignment solver optimizes the ordered
score matrix. When candidate counts differ, it pairs up to the smaller count.
A unique optimal assignment has the same chain associations regardless of
candidate order. When several assignments have the same optimal score, the
ordered matrix and compatible solver runtime make the choice reproducible.
An ambiguous assignment can differ from a legacy run. Supply both lists if
your input calls for a specific scientific association.

In `record-v1`, each declared template entry contributes a separate feature row
for its mapped chains. Distinct files with the same basename stem keep their
own rows, and repeating the same file creates another row. Compared with the
legacy filename-based grouping, this can change a template's relative weight,
the number of forced restraints, or which chains share visibility in a row.
To share one row across several chains, put their `chain_id` and `template_id`
lists in one entry.

For any template you provide, you can also specify a `force` flag which will use a potential to enforce that the backbone does not deviate excessively from the template during the prediction. When using `force` one must specify also the `threshold` field which controls the distance (in Angstroms) that the prediction can deviate from the template. 

### Properties (affinity)
`properties` is an optional field that allows you to specify whether you want to compute the affinity. If enabled, you must also provide the chain_id corresponding to the small molecule against which the affinity will be computed. Only one single small molecule can be specified for affinity computation. It must be a ligand chain (not a protein, DNA or RNA) and has to be at most 128 atoms counting heavy atoms and hydrogens kept by `RDKit RemoveHs`, however, we do not recommend running the affinity module with ligands significantly larger than 56 atoms (counted as above, limit set during training). At this point, Boltz only supports the computation of affinity of small molecules to protein targets, if ran with an RNA/DNA/co-factor target, the code will not crash but the output will be unreliable.


### Example

```yaml
version: 1
sequences:
  - protein:
      id: [A, B]
      sequence: MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEAPADSGELARRLDCDARAMRVLLDALYAYDVIDRIHDTNGFRYLLSAEARECLLPGTLFSLVGKFMHDINVAWPAWRNLAEVVRHGARDTSGAESPNGIAQEDYESLVGGINFWAPPIVTTLSRKLRASGRSGDATASVLDVGCGTGLYSQLLLREFPRWTATGLDVERIATLANAQALRLGVEERFATRAGDFWRGGWGTGYDLVLFANIFHLQTPASAVRLMRHAAACLAPDGLVAVVDQIVDADREPKTPQDRFALLFAASMTNTGGGDAYTFQEYEEWFTAAGLQRIETLDTPMHRILLARRATEPSAVPEGQASENLYFQ
      msa: ./examples/msa/seq1.a3m
  - ligand:
      id: [C, D]
      ccd: SAH
  - ligand:
      id: [E, F]
      smiles: 'N[C@@H](Cc1ccc(O)cc1)C(=O)O'
```




## Options

The following options are available for the `predict` command:

    boltz predict input_path [OPTIONS]

Examples of common options include:

* Adding `--use_msa_server` flag, Boltz auto-generates the MSA using the mmseqs2 server. 

* Adding the `--use_potentials` flag, Boltz uses an inference time potential that significantly improve the physical quality of the poses. The potentials also steer the pose sampled for affinity prediction, so the affinity is computed on a pose with the requested stereochemistry; this makes the affinity step about 2.4x slower.

#### Stereochemistry

Stereocentres, in ligands and in modified residues, are only enforced with `--use_potentials`. Without it, stereochemistry comes from the model alone, and it is often wrong. In a test on six chiral molecules (1 to 8 stereocentres each), predicted with and without a protein, each as given and as its mirror image:

- Without `--use_potentials`, about a quarter of samples had every stereocentre correct (15 of 60 alone, 8 of 30 in a protein). Mirror images of common molecules fared worst: they were usually predicted as the common form, for example dexamethasone in place of its enantiomer. Whole molecules were also sometimes predicted as their mirror image.
- With `--use_potentials`, every stereocentre came out correct, but 4 of 90 samples of rigid fused-ring molecules (morphine, a steroid) had a ring bond pulled apart instead. Sampling took 2.4 to 3 times as long.
- Confidence scores do not reveal either problem.

`boltz predict` prints a warning when an input has stereocentres and `--use_potentials` is off. Check the stereochemistry of predictions you rely on, especially for uncommon stereoisomers. The affinity step samples its own pose, which is steered only with `--use_potentials`, so without it the affinity can also be computed on a wrong stereoisomer.

* To predict a structure using 10 recycling steps and 25 samples (the default parameters for AlphaFold3) use (note however that the prediction will take significantly longer): `--recycling_steps 10 --diffusion_samples 25`


| **Option**               | **Type**        | **Default**                 | **Description**                                                                                                                                                                     |
|--------------------------|-----------------|-----------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--out_dir`              | `PATH`          | `./`                        | The path where to save the predictions.                                                                                                                                             |
| `--cache`                | `PATH`          | `~/.boltz`                  | The directory where to download the data and model. Will use environment variable `BOLTZ_CACHE` as an absolute path if set                                                          |
| `--checkpoint`           | `PATH`          | None                        | An optional checkpoint. Uses the provided Boltz-2 model by default.                                                                                                                 |
| `--devices`              | `INTEGER`       | `1`                         | The number of devices to use for prediction.                                                                                                                                        |
| `--accelerator`          | `[gpu,cpu,tpu]` | `gpu`                       | The accelerator to use for prediction.                                                                                                                                              |
| `--recycling_steps`      | `INTEGER`       | `3`                         | The number of recycling steps to use for prediction.                                                                                                                                |
| `--sampling_steps`       | `INTEGER`       | `200`                       | The number of sampling steps to use for prediction.                                                                                                                                 |
| `--diffusion_samples`    | `INTEGER`       | `1`                         | The number of diffusion samples to use for prediction.                                                                                                                              |
| `--max_parallel_samples` | `INTEGER` | `5`                       | maximum number of samples to predict in parallel. |
| `--step_scale`           | `FLOAT`         | `1.638` for Boltz-1 and `1.5` for Boltz-2                     | The step size is related to the temperature at which the diffusion process samples the distribution. The lower the higher the diversity among samples (recommended between 1 and 2). |
| `--output_format`        | `[pdb,mmcif]`   | `mmcif`                     | The output format to use for the predictions.                                                                                                                                       |
| `--num_workers`          | `INTEGER`       | `2`                         | The number of dataloader workers to use for prediction.                                                                                                                             |
| `--method`          | str       | None                         | The method to use for prediction.                                                                                                                             |
| `--preprocessing-threads`          | `INTEGER`       | `multiprocessing.cpu_count()` | The number of threads to use for preprocessing.                                                                                                                             |
| `--affinity_mw_correction`          | `FLAG`       | `False` | Whether to add the Molecular Weight correction to the affinity value head.                                                                                                                             |
| `--sampling_steps_affinity`          | `INTEGER`       | `200` | The number of sampling steps to use for affinity prediction.                                                                                                                             |
| `--diffusion_samples_affinity`          | `INTEGER`       | `5` | The number of diffusion samples to use for affinity prediction.                                                                                                                             |
| `--affinity_checkpoint`          | `PATH`          | None | An optional checkpoint for affinity. Uses the provided Boltz-2 model by default.                                                                                                                             |
| `--max_msa_seqs`          | `INTEGER`       | `8192` |The maximum number of MSA sequences to use for prediction.                                                                                                                             |
| `--subsample_msa`          | `FLAG`       | `False` | Whether to subsample the MSA.                                                                                                                             |
| `--num_subsampled_msa`          | `INTEGER`       | `1024` | The number of MSA sequences to subsample.                                                                                                                             |
| `--no_kernels`          | `FLAG`       | `False` | Disable FlashPairformer and cuEquivariance kernels for triangle updates.                                                                                                                             |
| `--override`             | `FLAG`          | `False`                     | Whether to override existing predictions if found.                                                                                                                                  |
| `--use_msa_server`       | `FLAG`          | `False`                     | Whether to use the msa server to generate msa's.                                                                                                                                    |
| `--msa_server_url`       | str             | `https://api.colabfold.com` | MSA server url. Used only if --use_msa_server is set.                                                                                                                               |
| `--msa_pairing_strategy` | str             | `greedy`                    | Pairing strategy to use. Used only if --use_msa_server is set. Options are 'greedy' and 'complete'                                                                                  |
| `--use_potentials`        | `FLAG`          | `False`                     | Whether to run the original Boltz-2 model using inference time potentials.                                                                                                        |
| `--write_full_pae` <br> `--no_write_full_pae`       | `FLAG`          | `True`                     | Whether to save the full PAE matrix as a file. Aggregated PAE summary fields are still written to the confidence JSON.                                                            |
| `--write_full_pde` <br> `--no_write_full_pde`       | `FLAG`          | `True`                     | Whether to save the full PDE matrix as a file.                                                                                                                                      |

## Output

After running the model, the generated outputs are organized into the output directory following the structure below:
```
out_dir/
├── lightning_logs/                                            # Logs generated during training or evaluation
├── predictions/                                               # Contains the model's predictions
    ├── [input_file1]/
        ├── [input_file1]_model_0.cif                          # The predicted structure in CIF format, with the inclusion of per token pLDDT scores
        ├── confidence_[input_file1]_model_0.json              # The confidence scores (confidence_score, ptm, iptm, ligand_iptm, protein_iptm, complex_plddt, complex_iplddt, complex_pde, complex_ipde, complex_pae, complex_ipae, chains_ptm, pair_chains_iptm, chains_pae, pair_chains_pae, the _unweighted variants of the four PAE summaries and, with --write_ipsae, pair_chains_ipsae and pair_chains_ipsae_directional)
        ├── affinity_[input_file1].json                        # The affinity scores (affinity_pred_value, affinity_probability_binary, affinity_pred_value1, affinity_probability_binary1, affinity_pred_value2, affinity_probability_binary2, affinity_pose_passed_checks)

        ├── pae_[input_file1]_model_0.npz                      # The predicted PAE score for every pair of tokens
        ├── pde_[input_file1]_model_0.npz                      # The predicted PDE score for every pair of tokens
        ├── plddt_[input_file1]_model_0.npz                    # The predicted pLDDT score for every token
        ...
        └── [input_file1]_model_[diffusion_samples-1].cif      # The predicted structure in CIF format
        ...
    └── [input_file2]/
        ...
└── processed/                                                 # Processed data used during execution 
```
The `predictions` folder contains a unique folder for each input file. The input folders contain `diffusion_samples` predictions saved in the output_format ordered by confidence score as well as additional files containing the predictions of the confidence model and affinity model. The `processed` folder contains the processed input files that the model uses during inference.

Each output folder includes a confidence `.json` file with aggregated confidence scores for that sample. Its structure is:
```yaml
{
    "confidence_score": 0.8367,       # Aggregated score used to sort the predictions, corresponds to 0.8 * complex_plddt + 0.2 * iptm (ptm for single chains)
    "ptm": 0.8425,                    # Predicted TM score for the complex
    "iptm": 0.8225,                   # Predicted TM score when aggregating at the interfaces
    "ligand_iptm": 0.0,               # ipTM but only aggregating at protein-ligand interfaces
    "protein_iptm": 0.8225,           # ipTM but only aggregating at protein-protein interfaces
    "complex_plddt": 0.8402,          # Average pLDDT score for the complex
    "complex_iplddt": 0.8241,         # Average pLDDT score when upweighting interface tokens
    "complex_pde": 0.8912,            # Contact-weighted average PDE score for the complex
    "complex_ipde": 5.1650,           # Contact-weighted average PDE score when aggregating at interfaces
    "complex_pae": 1.2034,            # Contact-weighted average PAE score for the complex
    "complex_ipae": 4.8123,           # Contact-weighted average PAE score when aggregating at interfaces; null when undefined
    "complex_pae_unweighted": 3.4512, # Unweighted average PAE score for the complex
    "complex_ipae_unweighted": 6.9310, # Unweighted average PAE score over all inter-chain pairs; binder-target PAE only for two chains (see below); null when undefined
    "chain_ids": {                    # Original input labels for confidence indices
        "0": "A",
        "1": "B"
    },
    "chains_ptm": {                   # Predicted TM score within each chain
        "0": 0.8533,
        "1": 0.8330
    },
    "pair_chains_iptm": {             # Predicted (interface) TM score between each pair of chains
        "0": {
            "0": 0.8533,
            "1": 0.8090
        },
        "1": {
            "0": 0.8225,
            "1": 0.8330
        }
    },
    "chains_pae": {                   # Contact-weighted average PAE within each chain; null when undefined
        "0": 0.9120,
        "1": null
    },
    "pair_chains_pae": {              # Contact-weighted average PAE between each ordered chain pair; null when undefined
        "0": {
            "0": 0.9120,
            "1": 4.8123
        },
        "1": {
            "0": 5.1030,
            "1": null
        }
    },
    "chains_pae_unweighted": {        # Unweighted average PAE within each chain; null when undefined
        "0": 2.1043,
        "1": null
    },
    "pair_chains_pae_unweighted": {   # Unweighted average PAE between each ordered chain pair; null when undefined
        "0": {
            "0": 2.1043,
            "1": 6.2017
        },
        "1": {
            "0": 7.6603,
            "1": null
        }
    },
    "pair_chains_ipsae": {            # Optional with --write_ipsae, symmetric, null when undefined
        "0": {
            "0": null,
            "1": 0.8312
        },
        "1": {
            "0": 0.8312,
            "1": null
        }
    },
    "pair_chains_ipsae_directional": { # ipSAE of chain j scored on the frames of chain i, null when undefined
        "0": {
            "0": null,
            "1": 0.8312
        },
        "1": {
            "0": 0.7905,
            "1": null
        }
    },
    "chiral_centers_checked": 8,      # Stereocentres in ligands and modified residues that were checked (Boltz-2)
    "chiral_centers_inverted": 0,     # ... predicted as their mirror image
    "chiral_centers_flattened": 0,    # ... predicted nearly planar
    "bonds_checked": 31,              # Bonds in ligands and modified residues that were checked
    "bonds_out_of_range": 0,          # ... more than 25% outside their normal length
    "structure_checks_passed": true   # No inverted or flattened stereocentre and no out-of-range bond
}
```
`chain_ids` maps confidence indices to original input chain labels for both
Boltz-1 and Boltz-2. Invalid chains are omitted, while surviving chains retain
their original confidence indices. For example, removing chain B from A/B/C
leaves `chain_ids` as `{"0": "A", "2": "C"}`. Coordinate output may renumber
the surviving chains independently.
Numeric keys in `chains_ptm`, `pair_chains_iptm`, and the per-chain PAE summaries
are preserved. JSON keys are strings: `chain_ids["1"]` identifies chain `"1"`
in those summaries. Native PDB/mmCIF chain names and coordinates are unchanged.

`confidence_score`, `ptm` and `plddt` scores (and their interface and individual chain analogues) have a range of [0, 1], where higher values indicate higher confidence. `pde` and `pae` scores have a unit of angstroms, where lower values indicate higher confidence. The aggregated `complex_pde`, `complex_ipde`, `complex_pae`, `complex_ipae`, `chains_pae`, and `pair_chains_pae` values are contact-weighted: each token pair counts in proportion to its predicted probability of being in contact, taken from the distogram. This is how Boltz aggregates PDE.

Each PAE summary also has an `_unweighted` counterpart (`complex_pae_unweighted`, `complex_ipae_unweighted`, `chains_pae_unweighted`, `pair_chains_pae_unweighted`): a plain average over all valid token pairs. This is the averaging used by the PAE metrics common in binder design, such as `pae_interaction` (Bennett et al., 2023). Contact weighting emphasizes pairs in contact, which tend to have low error, so the contact-weighted values are usually lower than their unweighted counterparts, often by a large margin, and should not be compared with such metrics. Use the contact-weighted values to judge the parts of the structure that are actually in contact.

Two caveats when using the unweighted values for binder screening:

- **`complex_ipae_unweighted` is binder–target PAE only for two chains.** It averages every pair of tokens on different chains. `pae_interaction` averages only binder–target pairs: the mean of the binder-to-target and target-to-binder blocks, with all non-binder chains treated as the target. With one binder chain and one target chain the two are the same. With a multi-chain target, `complex_ipae_unweighted` also includes the pairs *between target chains*, which are often confident and can make a poorly placed binder look good. Compute binder–target PAE from `pair_chains_pae_unweighted` instead. For binder chain `b` and target chains `t` with `n_t` tokens each:

  ```
  binder_to_target = sum_t( n_t * pair_chains_pae_unweighted[b][t] ) / sum_t( n_t )
  target_to_binder = sum_t( n_t * pair_chains_pae_unweighted[t][b] ) / sum_t( n_t )
  pae_interaction  = ( binder_to_target + target_to_binder ) / 2
  ```

  With a single target chain this is `(pair_chains_pae_unweighted[b][t] + pair_chains_pae_unweighted[t][b]) / 2`. A protein chain has one token per residue; a ligand has one token per atom. The weighting by `n_t` is exact when no tokens are excluded for lacking a valid frame, which is the normal case for proteins; otherwise compute the blocks directly from the full matrix in `pae_*.npz`. Use `chain_ids` to resolve the confidence indices to input labels. Confidence indices need not be contiguous after invalid-chain removal and may differ from the indices in coordinate output. Chains with identical sequences are grouped together, so these indices do not always follow input order.
- **The same averaging does not make a published threshold valid for Boltz.** Cutoffs such as `pae_interaction < 10` were calibrated on AlphaFold2's PAE. Boltz predicts its own PAE, and those cutoffs have not been validated on it. Treat them as a starting point and calibrate on your own data.

Both sets exclude padding and the diagonal. The unweighted values also exclude tokens without a valid frame on the aligned axis, as pTM and ipTM do, and match the definition proposed for upstream Boltz in [jwohlwend/boltz#707](https://github.com/jwohlwend/boltz/pull/707). `pair_chains_pae[i][j]` is the error of chain `j` when the structure is aligned on chain `i`, so it is not symmetric. Fields with no valid token pairs are written as `null`.

Pass `--write_ipsae` to native `boltz predict` with Boltz-1 or Boltz-2 to include the two ipSAE fields shown above. They are omitted by default. The option applies to structure confidence and works with `--no_write_full_pae`.

`pair_chains_ipsae` and `pair_chains_ipsae_directional` follow ipSAE2 ([Dunbrack, 2026](https://doi.org/10.64898/2026.11.02.763449)) with the defaults of its reference implementation, [DunbrackLab/IPSAE2](https://github.com/DunbrackLab/IPSAE2) v0.1.13 (an alpha release). For each valid frame of the aligned chain, the scored chain gives a mean of `1 / (1 + (PAE / d0)^2)` over its residues or atoms, and the best frame sets the directional score. The 10 Å PAE cutoff applies only to protein residues and nucleotides, with ligand atoms and ions always counting. For a scored protein, d0 is `1.24 * (n0 - 15)^(1/3) - 1.8` with a 2 Å floor, where n0 is the number of residues that pass. For anything else d0 is 2 Å. A residue tokenized per atom, such as a modified residue, counts once through the mean of its passing atoms. The symmetric score takes the larger direction for two chains of the same type and otherwise aligns on the more complex chain (protein, then nucleic acid, then ligand, then ion), as the reference does. Ions have no frame, so a pair of two ions is `null`.

In the directional table, row `i`, column `j` scores the error of chain `j` aligned on chain `i`. The keys are numeric asym IDs, mapped to input chain names by `chain_ids`. Frames use the Boltz pTM and ipTM mask. The reference CLI can infer frame validity from coordinates, which can differ for ligand atoms with collinear neighbours. Boltz identifies an ion as a single-atom nonpolymer chain whose element is on the reference ion list. Every chain pair is reported, including pairs without a heavy-atom contact within 5 Å that the reference CLI skips by default.

The diagonal, an absent chain ID from another record in the batch, and a direction with no valid alignment frame are `null`. A polymer direction with a valid frame and zero residues under or at the cutoff is scored as zero. Nonfinite polymer PAE is excluded. Nonfinite PAE for a ligand or ion in an eligible direction raises an error that can stop the run before a per-record failure receipt, including in `record-v1` and `strict-v1` runs.

The opt-in uses the PAE already in memory and adds a host transfer and float64 CPU scoring. Time and temporary memory grow with the number of samples and tokens, and scoring visits all chain pairs. Score interpretation depends on the reference version and settings. In particular, values and thresholds from earlier ipSAE implementations using a 1 Å protein d0 floor need their own calibration.

Record provenance names this reporting option `ipsae2-v0.1.13-boltz-frame-mask-all-pairs`. Existing legacy outputs follow the normal skip rules. An existing record receipt with different reporting settings cannot be reused to produce new files. Use any retained PAE and structures for downstream rescoring.

**Structure checks (Boltz-2).** The confidence scores measure positional error, not stereochemistry, so a sample with an inverted stereocentre scores the same as a correct one. Each sample is therefore checked against the same chirality and bond constraints that `--use_potentials` enforces:

- A stereocentre is *inverted* when its improper dihedral has the opposite sign to the input's configuration, and *flattened* when it is within 10° of planar, which is a dihedral of 0° or ±180°. Real stereocentres sit at roughly 29–40°. A stereocentre or bond whose geometry cannot be measured, because its atoms are collinear or its coordinates are not finite, counts as flattened or out of range.
- A bond is *out of range* when its length is more than 25% outside its expected range. This catches bonds pulled apart (for example a ring C–C stretched to 2–3 Å), not ordinary strain.

The checks cover ligands and modified residues, the parts that carry these constraints; standard amino acids and nucleotides are not checked. `structure_checks_passed` is `false` when any stereocentre is inverted or flattened, or any bond is out of range, and `boltz predict` prints how many written models failed. Failures are common without `--use_potentials` for molecules with stereocentres.

When predicting affinity, Boltz-2 samples its own poses of the binding pocket (steered with `--use_potentials`) and computes the affinity on the sample with the highest ipTM. That sample is now chosen among the samples that pass the checks, if any do; if all pass or none does, the choice is unchanged. `affinity_pose_passed_checks` in the affinity JSON says whether the pose used passed.

The output affinity `.json` file is organized as follows:
```yaml
{
    "affinity_pred_value": 0.8367,             # Predicted binding affinity from the ensemble model
    "affinity_probability_binary": 0.8425,     # Predicted binding likelihood from the ensemble model
    "affinity_pred_value1": 0.8225,            # Predicted binding affinity from the first model of the ensemble
    "affinity_probability_binary1": 0.0,       # Predicted binding likelihood from the first model in the ensemble
    "affinity_pred_value2": 0.8225,            # Predicted binding affinity from the second model of the ensemble
    "affinity_probability_binary2": 0.8402,    # Predicted binding likelihood from the second model in the ensemble
    "affinity_pose_passed_checks": true,       # Whether the pose used for affinity passed the structure checks
}
```

There are two main predictions in the affinity output: `affinity_pred_value` and `affinity_probability_binary`. They are trained on largely different datasets, with different supervisions, and should be used in different contexts. 

The `affinity_probability_binary` field should be used to detect binders from decoys, for example in a hit-discovery stage. It's value ranges from 0 to 1 and represents the predicted probability that the ligand is a binder.

The `affinity_pred_value` aims to measure the specific affinity of different binders and how this changes with small modifications of the molecule (*note that this implies that it should only be used when comparing different active molecules, not inactives*). This should be used in ligand optimization stages such as hit-to-lead and lead-optimization. It reports a binding affinity value as `log10(IC50)`, derived from an `IC50` measured in `μM`. Lower values indicate stronger predicted binding, for instance:
- IC50 of $10^{-9}$ M $\longrightarrow$ our model outputs $-3$ (strong binder)
- IC50 of $10^{-6}$ M $\longrightarrow$ our model outputs $0$ (moderate binder)
- IC50 of $10^{-4}$ M $\longrightarrow$ our model outputs $2$ (weak binder / decoy)


### Calculation of ΔG_binding (free binding energy):

`ΔG_binding [kcal/mol] ≈ -1.363 × (6 - affinity_pred_value)`

Here `6 - affinity_pred_value` is the pIC50, which is dimensionless. Converting it to ΔG additionally treats the IC50 as if it were an equilibrium dissociation constant, at 298 K and a 1 M standard state. Use the result with caution: an IC50 depends on the assay (for example on substrate concentration in an enzyme assay) and is not in general equal to K<sub>d</sub> or K<sub>i</sub>, so this ΔG is an estimate on a free-energy scale, not a measured binding free energy.

<details>
  <summary>Full derivation of ΔG_binding via pIC50 </summary>

#### Definitions:

`affinity_pred_value = log10(IC50)`, where IC50 is in μM.

`pIC50 = -log10(IC50 in M)`, where IC50 in M is the molar concentration.

#### Conversion of IC50 from μM to M to compute pIC50.

`IC50 (M) = IC50 (μM) * 10^-6`

If affinity_pred_value = log10(IC50 in μM), then:

`IC50 (μM) = 10^affinity_pred_value`

`IC50 (M) = 10^affinity_pred_value * 10^-6`

#### Taking the logarithm:

`log10(IC50 in M) = log10(10^affinity_pred_value * 10^-6) = affinity_pred_value - 6`

#### Calculate pIC50:

`pIC50 = -log10(IC50 in M)`

`pIC50 = -(affinity_pred_value - 6) = 6 - affinity_pred_value.`

`pIC50 = 6 - affinity_pred_value`


#### With this you can calculate ΔG_binding [kcal/mol]:

`ΔG_binding = -RT * ln(10) * pIC50`

Where:

`R = gas constant = 0.001987 kcal/(mol·K)`

`T = temperature` in Kelvin (typically 298 K for room temperature, ~25°C)

`ln(10) ≈ 2.3026`

`RT * ln(10) ≈ 0.001987 * 298 * 2.3026 ≈ 1.363 kcal/mol`

Thus, at 298 K:

`ΔG_binding [kcal/mol] ≈ -1.363 × pIC50`


</details>


## Authentication to MSA Server

When using the `--use_msa_server` option with a server that requires authentication, you can provide credentials in one of two ways:

### 1. Basic Authentication

- Use the CLI options `--msa_server_username` and `--msa_server_password`.
- Or, set the environment variables:
  - `BOLTZ_MSA_USERNAME` (for the username)
  - `BOLTZ_MSA_PASSWORD` (for the password, recommended for security)

**Example:**
```bash
export BOLTZ_MSA_USERNAME=myuser
export BOLTZ_MSA_PASSWORD=mypassword
boltz predict ... --use_msa_server
```
Or:
```bash
boltz predict ... --use_msa_server --msa_server_username myuser --msa_server_password mypassword
```

### 2. API Key Authentication

- Use the CLI options `--api_key_header` (default: `X-API-Key`) and `--api_key_value` to specify the header and value for API key authentication.
- Or, set the API key value via the environment variable `MSA_API_KEY_VALUE` (recommended for security).

**Example using CLI:**
```bash
boltz predict ... --use_msa_server --api_key_header X-API-Key --api_key_value <your-api-key>
```

**Example using environment variable:**
```bash
export MSA_API_KEY_VALUE=<your-api-key>
boltz predict ... --use_msa_server --api_key_header X-API-Key
```
If both the CLI option and environment variable are set, the CLI option takes precedence.

> If your server expects a different header, set `--api_key_header` accordingly (e.g., `--api_key_header X-Gravitee-Api-Key`).

---

**Note:**  
Only one authentication method (basic or API key) can be used at a time. If both are provided, the program will raise an error.


## Fasta format (deprecated)

FASTA format is still supported but is deprecated and only supports a limited subset of features compared to YAML.

| Feature  | Fasta              | YAML    |
| -------- |--------------------| ------- |
| Polymers | :white_check_mark: | :white_check_mark:   |
| Smiles   | :white_check_mark: | :white_check_mark:   |
| CCD code | :white_check_mark: | :white_check_mark:   |
| Custom MSA | :white_check_mark: | :white_check_mark:   |
| Modified Residues | :x:                |  :white_check_mark: |
| Covalent bonds | :x:                | :white_check_mark:   |
| Pocket conditioning | :x:                | :white_check_mark:   |
| Affinity | :x:                | :white_check_mark:   |


It contain entries as follows:

```
>CHAIN_ID|ENTITY_TYPE|MSA_PATH
SEQUENCE
```

The `CHAIN_ID` is a unique identifier for each input chain. The `ENTITY_TYPE` can be one of `protein`, `dna`, `rna`, `smiles`, `ccd` (note that we support both smiles and CCD code for ligands). The `MSA_PATH` is only applicable to proteins. By default, MSA's are required, but they can be omited by passing the `--use_msa_server` flag which will auto-generate the MSA using the mmseqs2 server. If you wish to use a custom MSA, use it to set the path to the `.a3m` file containing a pre-computed MSA for this protein. If you wish to explicitly run single sequence mode (which is generally advised against as it will hurt model performance), you may do so by using the special keyword `empty` for that protein (ex: `>A|protein|empty`). For custom MSA, you may wish to indicate pairing keys to the model. You can do so by using a CSV format instead of a3m with two columns: `sequence` with the protein sequences and `key` which is a unique identifier indicating matching rows across CSV files of each protein chain.

For each of these cases, the corresponding `SEQUENCE` will contain an amino acid sequence (e.g. `EFKEAFSLF`), a sequence of nucleotide bases (e.g. `ATCG`), a smiles string (e.g. `CC1=CC=CC=C1`), or a CCD code (e.g. `ATP`), depending on the entity.

As an example:

```yaml
>A|protein|./examples/msa/seq1.a3m
MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEAPADSGELARRLDCDARAMRVLLDALYAYDVIDRIHDTNGFRYLLSAEARECLLPGTLFSLVGKFMHDINVAWPAWRNLAEVVRHGARDTSGAESPNGIAQEDYESLVGGINFWAPPIVTTLSRKLRASGRSGDATASVLDVGCGTGLYSQLLLREFPRWTATGLDVERIATLANAQALRLGVEERFATRAGDFWRGGWGTGYDLVLFANIFHLQTPASAVRLMRHAAACLAPDGLVAVVDQIVDADREPKTPQDRFALLFAASMTNTGGGDAYTFQEYEEWFTAAGLQRIETLDTPMHRILLARRATEPSAVPEGQASENLYFQ
>B|protein|./examples/msa/seq1.a3m
MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEAPADSGELARRLDCDARAMRVLLDALYAYDVIDRIHDTNGFRYLLSAEARECLLPGTLFSLVGKFMHDINVAWPAWRNLAEVVRHGARDTSGAESPNGIAQEDYESLVGGINFWAPPIVTTLSRKLRASGRSGDATASVLDVGCGTGLYSQLLLREFPRWTATGLDVERIATLANAQALRLGVEERFATRAGDFWRGGWGTGYDLVLFANIFHLQTPASAVRLMRHAAACLAPDGLVAVVDQIVDADREPKTPQDRFALLFAASMTNTGGGDAYTFQEYEEWFTAAGLQRIETLDTPMHRILLARRATEPSAVPEGQASENLYFQ
>C|ccd
SAH
>D|ccd
SAH
>E|smiles
N[C@@H](Cc1ccc(O)cc1)C(=O)O
>F|smiles
N[C@@H](Cc1ccc(O)cc1)C(=O)O
```



## Troubleshooting

In legacy mode, a batch reported as failed during structure or affinity
prediction makes `boltz predict` exit nonzero after the current phase.
Successful outputs from that phase are kept. Failed batches count every
record, and failures are summed across distributed workers, including workers
without local failures. A failed legacy structure phase stops before affinity prediction.
Missing required `pre_affinity_*.npz` inputs also cause a nonzero exit before
affinity loading; existing affinity results are still skipped unless `--override`
is set. A fully successful run, including one that skips completed predictions,
exits zero.

When the Boltz-2 confidence head raises an error while constructing frames or
computing pTM, prediction preserves the original diagnostic. This also applies
during affinity prediction when that phase runs the confidence head. A caught
out-of-memory error prints the original message and skips the entire batch,
including all samples. Later batches in the phase can still finish. With
`record-v1` or `strict-v1`, the out-of-memory batch contains one record and is
staged as failed. Other exceptions abort the invocation immediately, before
ranking or writing the affected batch. Previously written output remains
available. An interrupted record may have no failure receipt, and earlier
ready stages may still be awaiting publication.

Before rerunning an interrupted invocation, reconcile its receipts and artifacts.
A deterministic error can recur on the same input after repeating its structure
calculation and can again prevent later inputs from running. With the legacy
skip policy, a pre-existing output directory can cause an input to be skipped
even if it contains only partial results from a past run.

During training the Boltz-2 confidence head also propagates frame and pTM
errors. Validation retains its existing out-of-memory handling and propagates
other errors from the head.

 - Denoiser conditioning caching is opt-in: set `BOLTZ_DENOISER_CACHE=on` to enable it, or `off` to disable it (the default). Boolean aliases `true/false` and `1/0` are accepted. Invalid values are rejected at prediction startup on both CPU and GPU. See [denoiser caching](denoiser-cache.md) for scope and memory limits.
 - If the FlashPairformer kernels from `opt_core` misbehave, set `BOLTZ_FLASHPAIRFORMER=off` to go back to the `cuequivariance` kernels while keeping them enabled.
 - A FlashPairformer kernel error disables that route for the rest of the process. Restart the process to retry it; changing `BOLTZ_FLASHPAIRFORMER` does not reset the failure. Out-of-memory errors still propagate.
 - After modifying model weights through `.data` or another operation that bypasses PyTorch's version tracking, call `boltz.model.layers.flashpairformer.clear_weight_caches()` before predicting again. Normal version-tracked parameter updates invalidate these caches automatically.
 - If optimized triangle kernels fail, use `--no_kernels` to disable FlashPairformer and cuEquivariance and use the PyTorch fallback. Performance may be lower.
