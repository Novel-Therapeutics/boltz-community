# boltz-community

Community-maintained fork of [Boltz](https://github.com/jwohlwend/boltz) with bug fixes, broader compatibility, and CI.

## What's different from upstream?

**Compatibility:**
- Apple Silicon (MPS) support: `boltz predict --accelerator mps` ([#1](https://github.com/Novel-Therapeutics/boltz-community/pull/1))
- Intel GPU (XPU) support: `boltz predict --accelerator xpu`. Thanks to [@UniversalBasicInc](https://github.com/Novel-Therapeutics/boltz-community/pull/20).
- Added `boltz-fix-macos-libomp` to fix `OMP: Error #15` on macOS: it points the duplicate `libomp.dylib` copies bundled by torch and scikit-learn at one runtime, instead of the unsafe `KMP_DUPLICATE_LIB_OK=TRUE` ([#15](https://github.com/Novel-Therapeutics/boltz-community/pull/15), thanks to [@fnachon](https://github.com/fnachon))
- Dependency pins relaxed from `==` to `>=`
- `fairscale` dependency removed — replaced with PyTorch built-in `torch.utils.checkpoint`
- `numpy<2.0` cap removed
- Requires Python 3.11+ and PyTorch 2.10+. CPU CI tests Python 3.11 with PyTorch 2.10.0 and Python 3.14 with PyTorch 2.10.0 and 2.15.0. Compatible with Lightning 2.6+

**Bug fixes:**

Version numbers below refer to boltz-community releases.

**Incorrect or potentially invalid predictions**

- Native Boltz-1 and Boltz-2 inference could silently substitute another record after an input failed. Since v2.5.1, the error propagates ([098d63f](https://github.com/Novel-Therapeutics/boltz-community/commit/098d63f))
- Boltz-2 CPU inference could produce distorted structures with incorrect bond lengths in `bf16-mixed`. Since v2.9.1, the CLI uses float32 on CPU ([#653](https://github.com/jwohlwend/boltz/issues/653))
- MSA featurization could lose homolog insertion counts by slicing each row from the previous row's deletion data. Native Boltz-1, native Boltz-2 and the experimental engine have read each row from the full chain array since v2.15.2. Predictions can differ when those features change ([#53](https://github.com/Novel-Therapeutics/boltz-community/pull/53), adapted from upstream [#734](https://github.com/jwohlwend/boltz/pull/734))
- Chains with identical sequences could lose distinct modifications or cyclic settings when grouped together. Since v2.15.1, parsing preserves each chain's settings, automatic MSA generation pairs only when there are distinct protein sequences and mmCIF output preserves chain-specific cyclic bonds ([#51](https://github.com/Novel-Therapeutics/boltz-community/pull/51), adapted from upstream [#728](https://github.com/jwohlwend/boltz/pull/728))
- CSV MSA parsing discarded duplicate sequences even when they had pairing keys for different taxa. Native parsing has retained those paired rows since v2.3.0 ([#584](https://github.com/jwohlwend/boltz/pull/584))
- Boltz-2 MSA featurization could include paired rows again as unpaired rows. v2.3.0 tracks paired rows by chain and sequence index ([#582](https://github.com/jwohlwend/boltz/pull/582))
- Cached or precomputed A3Ms could lose cross-chain pairing when parsed without a taxonomy database. Since v2.9.0, native parsing derives pairing keys from UniRef identifiers when available ([#627](https://github.com/jwohlwend/boltz/issues/627))
- Forced gapless template alignments could silently misalign residues around insertions or deletions. Since v2.9.0, alignment allows gaps and maps the resulting aligned segments ([#538](https://github.com/jwohlwend/boltz/pull/538))
- Symmetric-chain guidance used biased chain centers and incorrect atom gradients. v2.14.0 computes each mean from the valid atoms and distributes its gradient across them ([#43](https://github.com/Novel-Therapeutics/boltz-community/pull/43))
- Chiral restraints could be missing when ligands lacked assigned stereochemistry. v2.5.0 assigns stereochemistry before computing the constraints ([#589](https://github.com/jwohlwend/boltz/issues/589))
- Multi-CCD ligand parsing retained leaving atoms. v2.5.0 drops them when parsing these ligands ([#631](https://github.com/jwohlwend/boltz/issues/631))
- Forced contact restraints could lose all signal when union weights underflowed for large violations. v2.10.3 stabilizes the weight calculation ([#621](https://github.com/jwohlwend/boltz/issues/621), thanks to [#682](https://github.com/jwohlwend/boltz/pull/682))
- The sign of a term in the soft-OR contact gradient was incorrect. v2.10.3 corrects the derivative used for contact guidance ([7032160](https://github.com/Novel-Therapeutics/boltz-community/commit/7032160))
- Explicit YAML `bond` constraints between residues lacked guidance bounds and mmCIF `_struct_conn` records. v2.10.1 adds the bond-length bounds and the output connectivity ([#675](https://github.com/jwohlwend/boltz/issues/675))
- The Boltz-2 affinity pass sampled a separate pose without steering even when `--use_potentials` was set. In the reported chiral-ligand test, the unsteered affinity pose had the wrong stereochemistry. Since v2.12.0, the flag also enables physical steering for affinity, with constraints remapped to atoms retained by the pocket crop. The affinity step took about 2.4× as long with the flag in the reported test ([#30](https://github.com/Novel-Therapeutics/boltz-community/pull/30))
- Chiral restraints could encode the mirror orientation at three-coordinate R/S-labelled centers: sulfur with charge 0 or +1, or neutral phosphorus. v2.16.0 corrects the orientation ([#59](https://github.com/Novel-Therapeutics/boltz-community/pull/59), thanks to [@ss1738](https://github.com/ss1738))
- Out-of-range polymer residue references in pocket constraints (Boltz-1 and Boltz-2) or contact constraints (Boltz-2) could silently drop the intended contact. In v2.16.0, YAML parsing rejects invalid one-based residue indices, ligand atom names and chain names, including the pocket binder ([#65](https://github.com/Novel-Therapeutics/boltz-community/pull/65), adapted from [upstream #758](https://github.com/jwohlwend/boltz/pull/758) by [@zuhalsicim](https://github.com/zuhalsicim))

**Model inputs, sampling and physical constraints**

- v2.16.3 centers coordinates over valid atoms in native Boltz-1 and Boltz-2 diffusion sampling. Fixed-seed results can change even for a single padded record ([#82](https://github.com/Novel-Therapeutics/boltz-community/pull/82), adapted from upstream [#778](https://github.com/jwohlwend/boltz/pull/778)).
- v2.16.2 preserves explicit Boltz-2 covalent links when ordinary bonds project to the same token pair, regardless of bond order ([#78](https://github.com/Novel-Therapeutics/boltz-community/pull/78), informed by upstream [#763](https://github.com/jwohlwend/boltz/pull/763)).
- v2.16.2 preserves the historical Boltz-2 bond label for 63 verified modified polymer components regardless of internal bond order. Other or mismatched components keep the existing behavior ([#79](https://github.com/Novel-Therapeutics/boltz-community/pull/79)).
- Short guided native Boltz-2 runs without churn could crash when the first Feynman–Kac (FK) update occurred after diffusion step zero. v2.16.0 initializes the FK weights from the first recorded energy ([#67](https://github.com/Novel-Therapeutics/boltz-community/pull/67))
- Custom and server-generated CSV MSAs containing sequence text such as `NA` could fail or be skipped when pandas interpreted the text as missing. Since v2.15.2, native and experimental-engine parsing preserve sequence text, including with pandas 3.1 ([#54](https://github.com/Novel-Therapeutics/boltz-community/pull/54), adapted from upstream [#735](https://github.com/jwohlwend/boltz/pull/735))
- PDB templates could use inconsistent subchain IDs across models. v2.14.0 applies consistent IDs across models and entity metadata ([#42](https://github.com/Novel-Therapeutics/boltz-community/pull/42))
- Fixed relative MSA paths resolved from CWD instead of input file directory ([#500](https://github.com/jwohlwend/boltz/pull/500))
- Fixed CLI help/default mismatches and added option validation for MSA pairing strategy ([#463](https://github.com/jwohlwend/boltz/pull/463))
- v2.4.0 makes MSA subsampling default to enabled, so runs using the default can sample different MSA rows ([#628](https://github.com/jwohlwend/boltz/issues/628))
- MSAs aligned to a longer UniProt sequence could be rejected for a shorter input construct. Since v2.9.2, native inference trims the MSA to the construct, tolerating up to 5% mismatches ([#6](https://github.com/Novel-Therapeutics/boltz-community/pull/6))

**Confidence scores, ranking and affinity reporting**

- In mixed Boltz-2 structure batches, the batch-wide pTM fallback could use zero iPTM in a record's confidence score when another record had nonzero iPTM. This could change confidence scores even with one diffusion sample per record. In v2.16.0, each record uses pTM when its iPTM is effectively zero across all its samples, and iPTM otherwise. Sample ranking applies when a record has multiple samples, a combination previously unsupported in multi-record batches ([#60](https://github.com/Novel-Therapeutics/boltz-community/pull/60))
- Boltz-2 could replace failed frame or pTM calculations with zero scores. This could obscure the original error during structure output or sample concatenation, or cause affinity prediction to select a pose using zero iPTM. In v2.16.0, unexpected errors stop prediction before ranking or writing the affected batch. Out-of-memory errors report the cause and skip the batch ([#69](https://github.com/Novel-Therapeutics/boltz-community/pull/69))
- Added missing contact-weighted PAE summaries to `confidence_*.json` in v2.10.0. The fields `complex_pae`, `complex_ipae`, `chains_pae` and `pair_chains_pae` are also written with `--no_write_full_pae` ([#607](https://github.com/jwohlwend/boltz/issues/607))
- Fixed `--write_full_pae` and `--write_full_pde` being ignored, and added matching `--no_write_full_pae` and `--no_write_full_pde` flags ([#602](https://github.com/jwohlwend/boltz/pull/602))
- Affinity requests for repeated ligand binders could fail. Since v2.10.0, each requested binder copy gets its own `affinity_<record>_<chain>.json` ([#647](https://github.com/jwohlwend/boltz/issues/647))
- Corrected the sign in the documented binding-energy conversion ([#363](https://github.com/jwohlwend/boltz/pull/363))

**Output formats and chemical representation**

- v2.14.0 corrects PDB `CONECT` serials when atoms are missing and `TER` records for noncontiguous chain IDs ([#40](https://github.com/Novel-Therapeutics/boltz-community/pull/40))
- Fixed 2-char elements (Ca, Fe, Br, Cl) misidentified in PDB/mmCIF output ([#458](https://github.com/jwohlwend/boltz/issues/458))
- Fixed hardcoded "LIG" residue name in PDB HETATM records ([#630](https://github.com/jwohlwend/boltz/issues/630))
- Fixed mmCIF entity deduplication for chemically distinct ligands ([#630](https://github.com/jwohlwend/boltz/issues/630))
- PDB output lost ligand bond orders. Since v2.12.0, `CONECT` repeats partners for double and triple bonds ([#196](https://github.com/jwohlwend/boltz/pull/196), thanks to [@chr-szogun](https://github.com/chr-szogun))
- Fixed PDB output corrupting columns for multi-character chain names: each chain gets a unique one-character ID, with a warning ([#210](https://github.com/jwohlwend/boltz/pull/210), thanks to [@ameya98](https://github.com/ameya98))
- v2.12.0 restores the missing ring-closing bond in mmCIF output for `cyclic: true` polymers ([#710](https://github.com/jwohlwend/boltz/issues/710), thanks to [@TSC2412](https://github.com/TSC2412))

**Training and fine-tuning**

- During training and validation, chain symmetry matching could swap a kept chain for a dataset-masked copy. v2.16.2 excludes masked chains in Boltz-1 and Boltz-2 while keeping valid uncropped copies eligible ([#76](https://github.com/Novel-Therapeutics/boltz-community/pull/76), adapted from upstream [#773](https://github.com/jwohlwend/boltz/pull/773)).
- Boltz-2 could report a covalent bond to the first retained atom when the actual endpoint was outside the crop. In v2.16.2, the crop's bond metadata includes only bonds whose endpoints both remain in the crop ([#80](https://github.com/Novel-Therapeutics/boltz-community/pull/80)).
- Bounded chain symmetry searches could omit the original assignment. v2.16.1 preserves it in Boltz-1 and Boltz-2 ([#71](https://github.com/Novel-Therapeutics/boltz-community/pull/71), adapted from upstream [#765](https://github.com/jwohlwend/boltz/pull/765))
- PAE validation and confidence supervision could use resolved-atom masks from a different diffusion sample. v2.16.1 aligns targets and masks with each symmetry-matched sample ([#72](https://github.com/Novel-Therapeutics/boltz-community/pull/72), adapted from upstream [#767](https://github.com/jwohlwend/boltz/pull/767))
- The training-data Cα distance filter could reject valid protein chains containing nonstandard residues such as metal ions. Since v2.9.0, it checks only standard residues ([#576](https://github.com/jwohlwend/boltz/pull/576))
- Boltz-1 training configurations pointed to a nonexistent model module. v2.15.1 corrects the module path ([#50](https://github.com/Novel-Therapeutics/boltz-community/pull/50), upstream [#726](https://github.com/jwohlwend/boltz/pull/726))
- Fixed a possible stack overflow in training/validation data loading by bounding retries at 10 ([098d63f](https://github.com/Novel-Therapeutics/boltz-community/commit/098d63f))
- Fixed Boltz-2 fine-tuning/validation crashing on `self.validate_structure`, which the constructor never stored ([#11](https://github.com/Novel-Therapeutics/boltz-community/issues/11))
- The RCSB training preprocessing pipeline left cluster assignments and MSA references unset, producing uniform cluster weights and no MSAs during training. v2.10.6 populates `cluster_id` and `msa_id` for applicable records. Inference was unaffected ([#686](https://github.com/jwohlwend/boltz/issues/686), [#14](https://github.com/Novel-Therapeutics/boltz-community/issues/14))
- Fixed `ZeroDivisionError` in the learning-rate scheduler with warmup disabled (training only) ([#709](https://github.com/jwohlwend/boltz/pull/709), thanks to [@edusbarbosa](https://github.com/edusbarbosa))

**Reliability, crashes and error handling**

- Default mmCIF and PDB parsing could crash when computing chain interfaces. v2.15.2 fixes the call to the interface function ([#55](https://github.com/Novel-Therapeutics/boltz-community/pull/55), upstream [#738](https://github.com/jwohlwend/boltz/pull/738))
- Fixed ROCm DDP crashes by allocating tensors directly on the target device instead of CPU-then-move ([#654](https://github.com/jwohlwend/boltz/pull/654))
- Fixed MSA authentication headers forcing `Content-Type`, which breaks some MSA servers ([#488](https://github.com/jwohlwend/boltz/pull/488))
- Fixed broken v1 attention code path in `PairformerLayer` ([#602](https://github.com/jwohlwend/boltz/pull/602))
- Fixed SIGSEGV crash on ligands with invalid implicit valence ([#649](https://github.com/jwohlwend/boltz/issues/649))
- Fixed atom name overflow (>4 chars) crashing large molecule processing ([#494](https://github.com/jwohlwend/boltz/issues/494))
- Fixed null bytes in A3M files crashing MSA parsing ([#509](https://github.com/jwohlwend/boltz/issues/509))
- Fixed bfloat16 dtype mismatch in potentials ([#625](https://github.com/jwohlwend/boltz/issues/625))
- Minimal PyMOL-style mmCIF templates could fail to load when coordinate columns or entity tables were missing. In v2.16.2, both mmCIF parsers recover missing metadata and read the first block with coordinates. Empty CIF and PDB inputs report the original file path ([#77](https://github.com/Novel-Therapeutics/boltz-community/pull/77), upstream issue [#641](https://github.com/jwohlwend/boltz/issues/641), adapted from upstream PR [#776](https://github.com/jwohlwend/boltz/pull/776))
- Fixed `boltz predict` exiting with code 0 when every input fails validation ([0df0383](https://github.com/Novel-Therapeutics/boltz-community/commit/0df0383))
- Fixed affinity prediction crashing when structure prediction fails (covalent ligands, OOM); affected records are skipped with a warning ([#620](https://github.com/jwohlwend/boltz/issues/620), [#624](https://github.com/jwohlwend/boltz/issues/624))
- Fixed Boltz-2 checkpoint loading crash due to extra `mse_rotational_alignment` kwarg ([#644](https://github.com/jwohlwend/boltz/issues/644))
- Fixed direct Boltz-2 model use from checkpoint hyperparameters crashing during sampling when `steering_args` is missing ([#680](https://github.com/jwohlwend/boltz/issues/680))
- Fixed empty checkpoint files causing cryptic load aborts: empty cached weights are re-downloaded, with a clear error otherwise ([#664](https://github.com/jwohlwend/boltz/issues/664))
- Fixed cuEquivariance triangle multiplication crashes in v2.10.3 by falling back to PyTorch when kernels are unavailable ([#485](https://github.com/jwohlwend/boltz/issues/485), thanks to [#682](https://github.com/jwohlwend/boltz/pull/682))
- Fixed cuEquivariance triangle attention crashes in v2.10.5 by falling back to manual attention or SDPA when the kernel is unavailable ([#485](https://github.com/jwohlwend/boltz/issues/485))
- Fixed diffusion ignoring `--max_parallel_samples` when the sample count divides evenly, which could batch everything at once and run out of memory ([#7](https://github.com/Novel-Therapeutics/boltz-community/issues/7))
- Fixed PDB templates crashing with `IndexError` when Gemmi drops entity sequences; relative template paths now resolve from the YAML's directory ([#669](https://github.com/jwohlwend/boltz/issues/669))
- Fixed salt-form ligand SMILES aborting the whole affinity batch with an uncatchable RDKit error ([7407b86](https://github.com/Novel-Therapeutics/boltz-community/commit/7407b86))
- Raised MSA submit and download timeouts from 6.02 s to 300 s, removing spurious `api.colabfold.com` timeouts ([#688](https://github.com/jwohlwend/boltz/pull/688))
- Fixed transient MSA download errors being cached as `out.tar.gz` and later failing with `tarfile.ReadError`; downloads are validated before caching ([#18](https://github.com/Novel-Therapeutics/boltz-community/pull/18))
- Fixed chain ids over 5 characters being truncated and failing later with `KeyError`; they are now rejected with a clear error ([#181](https://github.com/jwohlwend/boltz/issues/181), [#188](https://github.com/jwohlwend/boltz/pull/188), thanks to [@alexcritschristoph](https://github.com/alexcritschristoph) and [@jsilter](https://github.com/jsilter))

**Improvements:**
- Native `boltz predict` supports opt-in per-input RNG isolation across folder order and loader workers with `--seed_policy record-v1`, an explicit `--seed`, and `--batch_size 1`. Native prediction defaults to `legacy`, and experimental `boltz2-opt` retains its existing seed behavior. ([#57](https://github.com/Novel-Therapeutics/boltz-community/pull/57), [prediction guide](docs/prediction.md#reproducible-individual-inputs))
- Native `--numerical_policy strict-v1` on CPU or single-device Linux CUDA requires `--seed_policy record-v1`, an explicit `--seed`, `--batch_size 1` and `--no_kernels`. CUDA also requires the launch-time `CUBLAS_WORKSPACE_CONFIG` setting described in the prediction guide. Strict receipts use the `strict-runtime-v2` identity and a separate execution audit. Historical strict receipts with earlier identities are incompatible with `strict-runtime-v2` reuse. On the tested Linux RTX PRO 6000 Blackwell runtime, the PR #57 source passed all 12 strict exact comparisons and both completed-result reuse checks. ([prediction guide](docs/prediction.md#strict-numerical-policy), [qualification report](https://github.com/Novel-Therapeutics/boltz-community/pull/57#validation-only-amendment--final-qualification-passed))
- Fixed training mmCIF records and added `--msa-dir` to link existing processed protein MSAs ([#38](https://github.com/Novel-Therapeutics/boltz-community/pull/38))
- `boltz predict` now exits nonzero if any prediction fails and preserves successful outputs ([#39](https://github.com/Novel-Therapeutics/boltz-community/pull/39))
- Added `chain_ids` to confidence JSON to map score indices to original input chain labels ([#41](https://github.com/Novel-Therapeutics/boltz-community/pull/41))
- Added Boltz-2 guidance for explicit intra-chain covalent bonds with `--use_potentials` ([#44](https://github.com/Novel-Therapeutics/boltz-community/pull/44))
- Published to PyPI as [`boltz-community`](https://pypi.org/project/boltz-community/): `pip install boltz-community` or `uv add boltz-community` ([#12](https://github.com/Novel-Therapeutics/boltz-community/issues/12))
- `boltz predict` now aborts when any input fails processing; `--skip_bad_inputs` skips them instead ([c4ab80c](https://github.com/Novel-Therapeutics/boltz-community/commit/c4ab80c))
- Deferred heavy imports (torch, rdkit, Lightning) so CLI help and input validation start instantly ([396275a](https://github.com/Novel-Therapeutics/boltz-community/commit/396275a))
- `--devices` accepts specific GPU IDs as well as a count, e.g. `--devices 0,1` ([#5](https://github.com/Novel-Therapeutics/boltz-community/pull/5))
- Added unweighted PAE summaries (`*_unweighted`) alongside the contact-weighted ones, for binder metrics such as `pae_interaction`. See [docs](docs/prediction.md) ([#707](https://github.com/jwohlwend/boltz/pull/707), thanks to [@AtharvaTilewale](https://github.com/AtharvaTilewale))
- Added `--batch_size` for Boltz-2 structure inference. Affinity stays single-record, and `--use_potentials` needs `--batch_size 1` ([#645](https://github.com/jwohlwend/boltz/issues/645))
- In v2.16.0, native Boltz-2 structure inference supports `--batch_size` and `--diffusion_samples` both above 1. The previous sequential confidence path supported multiple samples only with a single record per batch ([#60](https://github.com/Novel-Therapeutics/boltz-community/pull/60))
- v2.16.0 adds opt-in ipSAE2 reporting for native Boltz-1 and Boltz-2 structure predictions via `--write_ipsae`. It defaults to off and works with `--no_write_full_pae` ([#62](https://github.com/Novel-Therapeutics/boltz-community/pull/62))
- Documented that converting `affinity_pred_value` to ΔG treats an IC50 as a dissociation constant, which it is not in general ([#698](https://github.com/jwohlwend/boltz/pull/698), thanks to [@Michaelihc](https://github.com/Michaelihc))
- `boltz predict` warns when an input has stereocentres and `--use_potentials` is off; without it, stereochemistry is often wrong. See [Stereochemistry](docs/prediction.md#stereochemistry) ([#710](https://github.com/jwohlwend/boltz/issues/710))
- Added structure checks to Boltz-2's `confidence_*.json`: inverted or flattened stereocentres and out-of-range bonds per model. Affinity uses the best sample that passes ([#29](https://github.com/Novel-Therapeutics/boltz-community/pull/29))

**Performance improvements:**
- Packaged Anthropic's complete Boltz-2 optimization engine as the opt-in `boltz2-opt` command, including its `off`, `exact`, `fast` and `big` profiles. The shared `opt_core` provider is installed separately ([#37](https://github.com/Novel-Therapeutics/boltz-community/pull/37), [setup and behavior](docs/upstream-compatibility.md)).
- Qualified the experimental engine on RTX PRO 6000 Blackwell: fixed kernel admission and fused OPM shared-memory failures, and restored bitwise `exact`/`off` equality across all 39 output tensors for guided and unguided 636-token 8QLV seed 0 predictions on the recorded PyTorch 2.12.0+cu130 stack. `fast` and `big` retain their numerical and accuracy tradeoffs ([#48](https://github.com/Novel-Therapeutics/boltz-community/pull/48), [evidence](docs/upstream-compatibility.md#exact-output-equality-repair)).
- Reused activation casts and mask counts in Boltz-2 MSA inference, and released chunked OPM buffers earlier. Initial A10G layer benchmarks saved 13–50%; whole-prediction gain is unmeasured ([#34](https://github.com/Novel-Therapeutics/boltz-community/pull/34), [details](docs/msa-inference.md))
- Added opt-in denoiser conditioning reuse: `BOLTZ_DENOISER_CACHE=on` (off by default). A10G predictions took 0.19–0.65% less time with identical outputs and scores ([#35](https://github.com/Novel-Therapeutics/boltz-community/pull/35), [details](docs/denoiser-cache.md))
- Added Anthropic's FlashPairformer triangle kernels for Boltz-2 CUDA bf16 inference when `opt_core` is installed, with cuEquivariance/PyTorch fallbacks ([#33](https://github.com/Novel-Therapeutics/boltz-community/pull/33), [setup](#flashpairformer-kernels), thanks to [@MichalMalyska](https://github.com/MichalMalyska))
- Added optional FlashAttention-2 / SDPA via `--flash_attn` for lower memory use and faster attention on Ampere+ GPUs. Under CUDA autocast, the Boltz-2 sequence attention path can use bfloat16 where the stock path uses float32, so predictions and scores may differ ([#13](https://github.com/Novel-Therapeutics/boltz-community/pull/13))
- Checkpoints are staged on CPU before moving to the accelerator: ~1.75 s faster warm load and ~4.4 GiB less peak VRAM, for ~1 GiB more host RAM ([#16](https://github.com/Novel-Therapeutics/boltz-community/pull/16), thanks to [@corinwagen](https://github.com/corinwagen))
- Cached molecule file reads and symmetry deserialization across samples ([b2d9e06](https://github.com/Novel-Therapeutics/boltz-community/commit/b2d9e06))
- Removed a dead O(n_tokens × n_chains) loop in pocket distance computation ([6dae342](https://github.com/Novel-Therapeutics/boltz-community/commit/6dae342))
- Tensors across model modules now allocated directly on device instead of CPU-then-transfer ([#654](https://github.com/jwohlwend/boltz/pull/654))
- Vectorized the featurizer's MSA pairing fill, removing a per-row Python loop ([ba3f6cf](https://github.com/Novel-Therapeutics/boltz-community/commit/ba3f6cf))
- `process_atom_features` pre-allocates its arrays and fills `atom_to_token` per token, not per atom ([ba3f6cf](https://github.com/Novel-Therapeutics/boltz-community/commit/ba3f6cf))
- Skipped the redundant CCD archive download when the extracted `mols/` directory already exists ([#633](https://github.com/jwohlwend/boltz/issues/633))
- Set the `--preprocessing-threads` default from the CPUs available to the process to avoid CPU overcommit ([#564](https://github.com/jwohlwend/boltz/issues/564))
- Batched affinity diffusion with `--max_parallel_samples` capped at `--diffusion_samples_affinity`, replacing one sample per pass and yielding a reported roughly 5× speedup ([5103619](https://github.com/Novel-Therapeutics/boltz-community/commit/5103619))

**Tests & CI:**
- v2.16.1 adds offline chirality regression tests using deposited ligand coordinates, covering a false sulfur inversion, a genuine inversion, and carbon controls ([#74](https://github.com/Novel-Therapeutics/boltz-community/pull/74))
- Fixed layer test fixtures leaking PyTorch gradient state into later tests ([#45](https://github.com/Novel-Therapeutics/boltz-community/pull/45))
- **1,123 tests passed** on main commit [`7b82e26`](https://github.com/Novel-Therapeutics/boltz-community/commit/7b82e267560e22da8ec9c04ad7e715ca7a1b6a80) across the [CPU](https://github.com/Novel-Therapeutics/boltz-community/actions/runs/50701704041) and [GPU](https://github.com/Novel-Therapeutics/boltz-community/actions/runs/50701704083) test suites.
- GitHub Actions runs CPU tests on pushes to main and pull requests targeting main, and GPU tests on T4 runners on pushes to main

## Contributors

boltz-community builds on [Boltz](https://github.com/jwohlwend/boltz) by Jeremy Wohlwend, Gabriele Corso, Saro Passaro and the upstream contributors. GitHub doesn't list contributors on forks, so see the [contributors page](https://github.com/Novel-Therapeutics/boltz-community/graphs/contributors) for everyone with commits here.

Thanks to everyone whose code, upstream PRs or reports are in this fork:

- [Ryan Ho (@ryanhohoho)](https://github.com/ryanhohoho) contributed the original per-input RNG proposal and RNG-state capture and restore regression that record-v1 adapts. He reported MPS and Windows CUDA invariance checks for `record-v1` and investigated guided numerical drift and deterministic controls on a Windows RTX 3070 Ti. ([#57](https://github.com/Novel-Therapeutics/boltz-community/pull/57), [author's report](https://github.com/Novel-Therapeutics/boltz-community/pull/57#issuecomment-7650708989)) He also contributed the original implementation of multi-sample support for batched Boltz-2 structure inference, released in v2.16.0 ([#60](https://github.com/Novel-Therapeutics/boltz-community/pull/60)). He contributed the original ipSAE confidence reporting implementation ([#62](https://github.com/Novel-Therapeutics/boltz-community/pull/62)).
- [@ss1738](https://github.com/ss1738) contributed the chiral restraint orientation correction for three-coordinate sulfur and phosphorus centers and the deposited-ligand regression tests ([#59](https://github.com/Novel-Therapeutics/boltz-community/pull/59), [#74](https://github.com/Novel-Therapeutics/boltz-community/pull/74)).
- [@zuhalsicim](https://github.com/zuhalsicim) contributed the [upstream pocket and contact constraint validation](https://github.com/jwohlwend/boltz/pull/758) adapted in this fork.
- [@ZhiyuanChen](https://github.com/ZhiyuanChen) contributed the upstream chain symmetry identity fix, reported the PAE batch and symmetry-mask bugs, and contributed the upstream PAE patch adapted for validation and confidence supervision in this fork ([chain symmetry fix #765](https://github.com/jwohlwend/boltz/pull/765), [PAE report #766](https://github.com/jwohlwend/boltz/issues/766), [PAE patch #767](https://github.com/jwohlwend/boltz/pull/767)). He also reported modified-residue bond-order dependence and proposed distinguishing explicit links from ordinary bonds ([#762](https://github.com/jwohlwend/boltz/issues/762), [#763](https://github.com/jwohlwend/boltz/pull/763)). He reported that padding shifted the diffusion centroid and contributed the upstream fix adapted in v2.16.3 ([centering report #777](https://github.com/jwohlwend/boltz/issues/777), [centering patch #778](https://github.com/jwohlwend/boltz/pull/778)).
- [@strawberryHunter](https://github.com/strawberryHunter): MSA deletion-feature correction
- [@Kulraj69](https://github.com/Kulraj69): CSV MSA sequence parsing
- [@shnksi](https://github.com/shnksi): mmCIF/PDB interface computation fix
- [Gayam Prasanna Kumar Reddy (@siddugayam)](https://github.com/siddugayam) contributed upstream fixes for dataset-masked chain symmetry ([#773](https://github.com/jwohlwend/boltz/pull/773)) and mmCIF template parsing ([#776](https://github.com/jwohlwend/boltz/pull/776)), both adapted in this fork.
- [@SaifSyed08](https://github.com/SaifSyed08) contributed chain modification and cyclic grouping fixes and training configuration targets, and reported the dataset-masked chain symmetry bug ([#733](https://github.com/jwohlwend/boltz/issues/733)).
- [Anthropic](https://github.com/anthropics/uplifting-biomolecular-modeling) and the upstream optimization-kit contributors: the original Boltz-2 optimization engine, FlashPairformer kernels and shared `opt_core` provider, released under Apache-2.0. Their copyright, licensing and third-party notices are preserved with the packaged engine.
- [Richard Shuai (@richardshuai-ant)](https://github.com/richardshuai-ant): [initial public release](https://github.com/anthropics/uplifting-biomolecular-modeling/commit/f4f62fa6592ae4938d49b1757bea0cfeff9f468e) of Anthropic's model-optimization kits.
- [@UniversalBasicInc](https://github.com/UniversalBasicInc): Intel GPU support
- [@corinwagen](https://github.com/corinwagen): CPU checkpoint staging
- [@monken](https://github.com/monken): MSA result-download validation ([#18](https://github.com/Novel-Therapeutics/boltz-community/pull/18))
- [@fnachon](https://github.com/fnachon): macOS libomp fix
- [@AtharvaTilewale](https://github.com/AtharvaTilewale): unweighted PAE summaries
- [@edusbarbosa](https://github.com/edusbarbosa): scheduler fix with warmup disabled
- [@chr-szogun](https://github.com/chr-szogun): ligand bond orders in PDB output
- [@ameya98](https://github.com/ameya98): PDB chain IDs
- [@alexcritschristoph](https://github.com/alexcritschristoph) and [@jsilter](https://github.com/jsilter): chain id length
- [@Michaelihc](https://github.com/Michaelihc): affinity-to-ΔG documentation
- [@TSC2412](https://github.com/TSC2412): cyclic D-peptide stereochemistry report
- [@MichalMalyska](https://github.com/MichalMalyska): FlashPairformer integration and H100 native-path validation
- [@AubakirovArman](https://github.com/AubakirovArman) (Arman Aubakirov): multi-model templates, intra-chain covalent guidance, prediction failure reporting, training metadata, and confidence chain labels
- [@davrens101](https://github.com/davrens101) (Davis Rens): center-of-mass potential and PDB connectivity fixes

## Contributing

Pull requests are welcome! If you have a bug fix, test improvement, or compatibility enhancement, please open a PR.

## Installation

Use Python 3.11 or newer and PyTorch 2.10 or newer in a fresh environment.
Compiled dependency minimums include Python 3.14 wheels. PyTorch's macOS
wheels for these runtimes target Apple Silicon. On Intel macOS, use a Linux
CPU environment or container.

Install from PyPI:

```
pip install boltz-community
```

With CUDA kernels:

```
pip install "boltz-community[cuda]"
```

`uv` works the same way:

```
uv add boltz-community            # or: uv add "boltz-community[cuda]"
```

If you are installing on CPU-only or non-CUDA GPU hardware, omit `[cuda]`. Note that the CPU version is significantly slower than the GPU version.

The `[cuda]` extra installs the CUDA 13 cuEquivariance packages, whose
PyTorch adapter requires PyTorch 2.11 or newer. GPU CI targets PyTorch 2.15
with CUDA 13.2, which requires a compatible driver and a Turing (sm_75) or
newer GPU. CPU, Apple Silicon and Intel GPU installations use their respective
PyTorch builds. The experimental engine has additional requirements.

### Experimental Anthropic engine

The distribution includes Anthropic's original Boltz-2 engine and its reference
numerical source, with community packaging and Blackwell adaptations. Install
the separately distributed `opt_core` provider as described below. Select the
engine explicitly through `boltz2-opt`; normal `boltz predict` uses the community
inference path.

```sh
boltz2-opt check --mode exact --json
boltz2-opt pred --mode exact --input complex.yaml --out_dir output_exact --seed 0
```

Use a fresh output directory. The engine preserves the upstream profiles'
precision and runtime gates, with the MSA input corrections above applied to all
profiles. Its `off` baseline also uses the original numerical path. Recorded
Blackwell comparisons predate these input corrections. Its `fast` and `big`
profiles change numerical results and can reduce accuracy on individual targets.
The Blackwell bitwise results
above apply to the recorded PyTorch 2.12.0+cu130 stack, not every currently
installable dependency combination. Optimized profiles have not been qualified
on PyTorch 2.15. See [runtime requirements, behavioral differences and validation](docs/upstream-compatibility.md)
before choosing a profile for a scientific run.

### FlashPairformer kernels

Anthropic's [uplifting-biomolecular-modeling](https://github.com/anthropics/uplifting-biomolecular-modeling) release includes `opt_core`, a package of FlashPairformer kernels (Triton and prebuilt CUDA) for the Pairformer's triangle attention and triangle multiplication. It is not on PyPI. Install it the way that repository documents, as an editable install from a clone, so that its prebuilt CUDA kernels are found (a regular `pip install` of `common/opt_core` leaves some of them out, and those calls then use the slower Triton kernels):

```
pip install "boltz-community[cuda]"
git clone https://github.com/anthropics/uplifting-biomolecular-modeling.git
git -C uplifting-biomolecular-modeling checkout f4f62fa6592ae4938d49b1757bea0cfeff9f468e
pip install -e uplifting-biomolecular-modeling/common/opt_core
```

Validation used `opt_core` 0.5.228.0 at commit [`f4f62fa6592ae4938d49b1757bea0cfeff9f468e`](https://github.com/anthropics/uplifting-biomolecular-modeling/commit/f4f62fa6592ae4938d49b1757bea0cfeff9f468e), pinned above. [H100 validation](https://github.com/Novel-Therapeutics/boltz-community/pull/33#issuecomment-6431821434) passed 23 CUDA tests and 3 interface checks, including native weight-update invalidation, plus a 384-token prediction using both native directions. For other revisions, run `TestOptCoreInterface` in `tests/model/layers/test_flashpairformer.py` to check the required APIs, including `trimul.native.shared_geometries()` and `payload_cache()`.

When `opt_core` is importable, `boltz predict` uses it by default on NVIDIA GPUs with compute capability 8.0 or newer (A100, H100, and later). For each call, `opt_core` picks the kernel it measured fastest for the GPU and input size. Any call it cannot serve (an unsupported GPU or shape, a missing prebuilt binary, a kernel error) runs on cuEquivariance, and without cuEquivariance on PyTorch, as before. A kernel error disables FlashPairformer for the rest of the process with a warning.

The route is limited to Boltz-2 evaluation with gradients disabled and CUDA bf16 autocast enabled. Boltz-1, training (including no-grad recycling passes), and the fp32 affinity module keep their existing kernel paths.

Only calls inside `Boltz2.forward` enter this scope automatically; calling the triangle layers directly keeps the existing kernels unless you explicitly enter `boltz.model.layers.flashpairformer.inference_scope()` under the same inference conditions.

Set `BOLTZ_FLASHPAIRFORMER` to choose the tier:

- `fast` (default): the fastest kernels; outputs differ from cuEquivariance by bf16 rounding.
- `exact`: only kernels that are bit-identical to cuEquivariance on a stack Anthropic measured; everything else runs cuEquivariance.
- `off`: never use `opt_core`.

Changes to `BOLTZ_FLASHPAIRFORMER` take effect on subsequent calls in the same process. After a kernel error has disabled the route, restart the process to enable it again; changing the tier does not clear that failure.

Normal PyTorch parameter updates invalidate packed triangle-multiplication weights automatically, including opt_core's shared native caches. For custom weight changes that bypass version tracking (such as writes through `.data`), call `boltz.model.layers.flashpairformer.clear_weight_caches()` before predicting again. Triangle multiplication with weights created inside `torch.inference_mode()` uses the existing fallback because those weights have no mutation counter.

`--no_kernels` turns off FlashPairformer along with cuEquivariance.

### Installing the bleeding-edge `main` branch

```
pip install "boltz-community @ git+https://github.com/Novel-Therapeutics/boltz-community.git"
```

### Apple Silicon (MPS)

On Macs with Apple Silicon, you can run inference on the GPU via MPS:

```
boltz predict input.yaml --accelerator mps --use_msa_server
```

MPS mode automatically uses float32 precision and single-device execution. Performance is slower than CUDA but significantly faster than CPU.

Several wheels (torch, scikit-learn) bundle their own copy of `libomp.dylib`, and
loading more than one OpenMP runtime into the same process crashes with an `OMP:
Error` about libomp being initialized twice. The common workaround
`KMP_DUPLICATE_LIB_OK=TRUE` silences the safety check but is officially unsafe
per libomp's own warning text. Instead, repoint the duplicate copies at a single
canonical libomp so only one is ever loaded:

```
boltz-fix-macos-libomp
```

Safe to re-run and to run again after upgrading torch or scikit-learn.

### Intel GPUs (XPU)

On Intel GPUs, install PyTorch's XPU build first, then Boltz, and run with `--accelerator xpu`:

```
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install boltz-community
boltz predict input.yaml --accelerator xpu --use_msa_server
```

XPU mode uses bf16 mixed precision, as on CUDA, and runs on a single device. To pick a card, set
`ZE_AFFINITY_MASK=<index>`, the Intel counterpart of `CUDA_VISIBLE_DEVICES`. With `--seed`,
deterministic algorithms are switched on (about 3% slower); reruns were byte-identical in testing, but
this is empirical for the operations Boltz uses today rather than guaranteed.
Tested on an Intel Arc Pro B70 with PyTorch 2.14.

## Releasing

Releases are tag-driven. Pushing a `v*.*.*` tag triggers [.github/workflows/release.yml](.github/workflows/release.yml), which builds the sdist + wheel, validates them with `twine check`, and publishes to PyPI via [PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/) (OIDC) — no long-lived API token is stored in this repo.

### One-time setup (PyPI side)

1. The [`boltz-community` project](https://pypi.org/project/boltz-community/) already exists. Maintainers only need to verify its publishing configuration when setting up or changing credentials.
2. Open the project's *Publishing* settings and verify a Trusted Publisher with:
   - **Owner:** `Novel-Therapeutics`
   - **Repository:** `boltz-community`
   - **Workflow filename:** `release.yml`
   - **Environment:** `pypi`
3. In the GitHub repo Settings → Environments, create an environment named `pypi`. Optionally add a required-reviewer rule so a publish has to be approved by a maintainer before the OIDC exchange runs.

### Per-release flow

1. Land all changes on `main`.
2. Bump `version` in [pyproject.toml](pyproject.toml).
3. Refresh the reviewed engine contract with `python3 scripts/update_upstream_contract.py`, then add release changes and verified contributor credits to this README. Build the sdist and wheel, run `twine check`, and verify both carry the engine assets, licenses, notices and autoload hook. Confirm CPU and GPU CI on the release commit.
4. Commit as `Release X.Y.Z` and push `main`.
5. Tag the release commit: `git tag -a vX.Y.Z -m "Release X.Y.Z" && git push origin vX.Y.Z`.
6. The release workflow builds, checks, and publishes the artifacts to PyPI. Watch the run under the *Actions* tab.
7. Create the GitHub release with the release notes (see prior releases for the *Highlights / Details / Commits since* structure).

### Recovering from a failed publish

PyPI rejects re-uploading the same version. If the build succeeded but the publish step failed (e.g. environment approval timed out), you can re-run the *Publish to PyPI* job from the Actions tab without re-tagging. If a version is published but broken, **bump the patch and ship a new release** — never delete or yank without a follow-up that supersedes it.

---

*Everything below is from the upstream Boltz README.*

---

<div align="center">
  <div>&nbsp;</div>
  <img src="docs/boltz2_title.png" width="300"/>

[Boltz-1](https://doi.org/10.1101/2024.11.19.624167) | [Boltz-2](https://doi.org/10.1101/2025.06.14.659707) |
[Slack](https://boltz.bio/join-slack) <br> <br>
</div>



![](docs/boltz1_pred_figure.png)


## Introduction

Boltz is a family of models for biomolecular interaction prediction. Boltz-1 was the first fully open source model to approach AlphaFold3 accuracy. Our latest work Boltz-2 is a new biomolecular foundation model that goes beyond AlphaFold3 and Boltz-1 by jointly modeling complex structures and binding affinities, a critical component towards accurate molecular design. Boltz-2 is the first deep learning model to approach the accuracy of physics-based free-energy perturbation (FEP) methods, while running 1000x faster — making accurate in silico screening practical for early-stage drug discovery.

The original Boltz code and weights are provided under MIT license. This community distribution also includes Anthropic's Apache-2.0 optimization engine and third-party components under their own licenses; see [License](#license). For more information about the model, see the [Boltz-1](https://doi.org/10.1101/2024.11.19.624167) and [Boltz-2](https://doi.org/10.1101/2025.06.14.659707) technical reports. To discuss updates, tools and applications join our [Slack channel](https://boltz.bio/join-slack).

## Inference

You can run inference using Boltz with:

```
boltz predict input_path --use_msa_server
```

`input_path` should point to a YAML file, or a directory of YAML files for batched processing, describing the biomolecules you want to model and the properties you want to predict (e.g. affinity). To see all available options: `boltz predict --help` and for more information on these input formats, see our [prediction instructions](docs/prediction.md). By default, the `boltz` command will run the latest version of the model.


### Binding Affinity Prediction
There are two main predictions in the affinity output: `affinity_pred_value` and `affinity_probability_binary`. They are trained on largely different datasets, with different supervisions, and should be used in different contexts. The `affinity_probability_binary` field should be used to detect binders from decoys, for example in a hit-discovery stage. Its value ranges from 0 to 1 and represents the predicted probability that the ligand is a binder. The `affinity_pred_value` aims to measure the specific affinity of different binders and how this changes with small modifications of the molecule. This should be used in ligand optimization stages such as hit-to-lead and lead-optimization. It reports a binding affinity value as `log10(IC50)`, derived from an `IC50` measured in `μM`. More details on how to run affinity predictions and parse the output can be found in our [prediction instructions](docs/prediction.md).

## Authentication to MSA Server

When using the `--use_msa_server` option with a server that requires authentication, you can provide credentials in one of two ways. More information is available in our [prediction instructions](docs/prediction.md#authentication-to-msa-server).
 
## Training

⚠️ **Coming soon: updated training code for Boltz-2!**

If you're interested in retraining the model, currently for Boltz-1 but soon for Boltz-2, see our [training instructions](docs/training.md).


## Contributing

We welcome external contributions and are eager to engage with the community. Connect with us on our [Slack channel](https://boltz.bio/join-slack) to discuss advancements, share insights, and foster collaboration around Boltz-2.

On recent NVIDIA GPUs, Boltz leverages the acceleration provided by [NVIDIA  cuEquivariance](https://developer.nvidia.com/cuequivariance) kernels, and by Anthropic's FlashPairformer kernels when [`opt_core`](https://github.com/anthropics/uplifting-biomolecular-modeling) is installed. Boltz also runs on Tenstorrent hardware thanks to a [fork](https://github.com/moritztng/tt-boltz) by Moritz Thüning.

## License

The Boltz model, weights and community code are available under the [MIT License](LICENSE).
The packaged Anthropic engine is licensed under [Apache-2.0](src/boltz/_anthropic_engine/engine/LICENSE),
with its [copyright and attribution notice](src/boltz/_anthropic_engine/engine/NOTICE)
and [third-party notices](src/boltz/_anthropic_engine/engine/THIRD_PARTY_NOTICES.md)
and license texts included in source and built distributions. Bundled third-party
components retain their own licenses. Both the MIT and Apache-2.0 components
permit academic and commercial use under their respective terms.


## Cite

If you use this code or the models in your research, please cite the following papers:

```bibtex
@article{passaro2025boltz2,
  author = {Passaro, Saro and Corso, Gabriele and Wohlwend, Jeremy and Reveiz, Mateo and Thaler, Stephan and Somnath, Vignesh Ram and Getz, Noah and Portnoi, Tally and Roy, Julien and Stark, Hannes and Kwabi-Addo, David and Beaini, Dominique and Jaakkola, Tommi and Barzilay, Regina},
  title = {Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction},
  year = {2025},
  doi = {10.1101/2025.06.14.659707},
  journal = {bioRxiv}
}

@article{wohlwend2024boltz1,
  author = {Wohlwend, Jeremy and Corso, Gabriele and Passaro, Saro and Getz, Noah and Reveiz, Mateo and Leidal, Ken and Swiderski, Wojtek and Atkinson, Liam and Portnoi, Tally and Chinn, Itamar and Silterra, Jacob and Jaakkola, Tommi and Barzilay, Regina},
  title = {Boltz-1: Democratizing Biomolecular Interaction Modeling},
  year = {2024},
  doi = {10.1101/2024.11.19.624167},
  journal = {bioRxiv}
}
```

In addition if you use the automatic MSA generation, please cite:

```bibtex
@article{mirdita2022colabfold,
  title={ColabFold: making protein folding accessible to all},
  author={Mirdita, Milot and Sch{\"u}tze, Konstantin and Moriwaki, Yoshitaka and Heo, Lim and Ovchinnikov, Sergey and Steinegger, Martin},
  journal={Nature methods},
  year={2022},
}
```
