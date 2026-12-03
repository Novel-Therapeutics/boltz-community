# MSA deletion inputs

Native Boltz-1, native Boltz-2 and the experimental engine preserve the full
chain deletion array while reading each sequence's `[del_start:del_end]` range.
Previously the loop replaced that array with its previous sequence's slice.
An insertion-free query emptied it, losing all later insertion counts. A query
with insertions could retain its own counts while still losing later counts;
the defect did not universally produce zeros.

This adapts [upstream #734](https://github.com/jwohlwend/boltz/pull/734) at
`fa35235f99dc75a60ad44d8deba37184d73883ee`. The change restores information
already recorded by the A3M and CSV parsers, including CSV from MSA-server
processing. It affects `has_deletion`, `deletion_value`, `deletion_mean` and
Boltz-2 affinity's deletion mean. Native training and fine-tuning use these
featurizers too. Feature transforms, pairing, sampling and padding are unchanged.

The corrected default also applies to every engine profile and its affinity
child. Bootstrap installs a reviewed derivative of the reference pairing
function, using the same reference helpers. Using the native function instead
would introduce unrelated pairing and query-trimming changes. The original
reference source is retained unchanged for provenance; reproducing historical
predictions requires their recorded distribution/source and runtime.

The engine contract and `check` metadata declare `msa-deletions-v1`, and
transcripts/output markers identify the complete source-contract hash. The
derivative is included in source verification. A version string alone cannot
identify this change: it was prepared after the v2.15.1 source snapshot
`d91963a31900df736accc2eaf6e722b8ebf9f586` without a release/version bump.
For native prediction comparisons, keep the exact commit, installed-source and
runtime hashes in the experiment manifest; ordinary native output files do not
automatically carry all that provenance.

## Evidence and limits

CPU regressions cover real parser-to-featurizer insertion counts, including an
insertion-bearing query, empty intermediate rows, trimming and zero-insertion
controls. They check downstream channels, padding and affinity features. Engine
tests install the actual bootstrap in a fresh interpreter, compare unaffected
MSA/paired outputs and RNG states with the historical function, and constrain
the derivative to the deletion-loop correction.

This establishes an input-feature correction. Historical source ordering supports
restoring populated features but does not establish private checkpoint training
provenance. Neither an accuracy improvement nor improved confidence calibration
has been established. Existing engine parity/Blackwell benchmark receipts remain
immutable evidence for their historical sources and inputs; they do not validate
the corrected prediction behavior or imply a new speed result.

## Bounded prediction comparison for separate approval

No GPU launch is part of this implementation. Before requesting launch approval:

1. Recover the retained inputs, reference assemblies and receipts identified in
   the [engine parity](benchmarks/anthropic-engine-parity.json),
   [source-port](benchmarks/anthropic-source-port-validation.json) and
   [Blackwell equality](benchmarks/blackwell-exact-bitwise-equality.json) reports.
   Inventory completed, in-flight, failed and unknown native/submission/scoring
   attempts. Reconcile unknown replies and let owned in-flight work finish before
   reassigning it. Missing diagnostics or a missing reply do not justify a rerun.
2. On CPU, validate hashes and featurize candidate inputs before selecting them.
   Prefer two retained insertion-bearing reference complexes, such as 8QLV and
   8JEO only if their usable MSAs and exact assemblies are available, plus one
   verified insertion-free control. Record which parser produced each MSA.
   Reject inputs whose unrelated parser/pairing/trimming differences confound
   the comparison. The shipped custom-MSA example needs special care because
   native and historical engine query trimming differ.
3. Freeze input/MSA/template/assembly hashes, checkpoint, parser/pairing/crop
   decisions, precision/backend, device/runtime, recycling, diffusion, sample,
   steering and selection settings. Compare each route with its own baseline.
   Pin native baseline and historical engine `off` to the target snapshot above
   and its source contract; if integration introduces an effective input change,
   choose and record a suitable candidate-parent baseline before approval.
   Verify within each pair that only deletion-derived prepared tensors differ,
   and initial model RNG states match. Do not compare different routes as though
   deletion correction were their only difference.
4. Propose seeds 0 and 1, one sample per seed: native Boltz-2 baseline/corrected,
   and engine historical `off`/corrected `off`/corrected `exact`. Three inputs
   times two seeds times five variants is at most 30 request identities, reduced
   by scientifically compatible saved/in-flight results. Begin with one
   insertion-bearing input/seed (at most five requests), inspect it, then expand.
   No `fast`/`big` sweep or affinity accuracy claim is included. Boltz-1 GPU
   prediction is a separate possible extension; CPU feature tests cover it here.
5. Present a concrete idle-device/runtime choice, current price and estimated
   GPU time before approval. Four GPU-hours is a proposed ceiling, not a measured
   estimate or authorization. Use existing compatible timing evidence to size the
   work; reduce the matrix and request approval if it cannot fit. Do not pause
   production jobs, buy infrastructure or silently exceed the approved budget.

Report completion, finite outputs, prepared-tensor and coordinate differences,
confidence/pLDDT/pTM/ipTM changes separately from chain-aligned lDDT and complex
DockQ against a hashed reference and explicit chain mapping. Corrected engine
`off`/`exact` should be compared on the same supported pinned stack; this is new
qualification evidence. For an unguided deterministic zero-deletion control,
require unchanged tensors and outputs. If guidance or nondeterministic CUDA
operations are needed, agree on a measured variability/tolerance policy before
dispatch; investigate a failed control rather than silently relaxing it.

Compare only the two retained seed outputs' ordering under the frozen selection
rule with their reference quality. This tiny selected panel cannot establish
general accuracy, confidence calibration or search-population ranking quality.
Record both improvements and regressions. A material regression requires
investigation and a rollout decision, not post-hoc gate changes. Retain new
results as separate evidence, without overwriting historical reports.

Scientific request identity includes exact sequence/target assembly and input
hashes, seed, model/checkpoint/settings, backend/precision and predictor
source/runtime hashes. A source correction is an intentional new identity with
an explicitly recorded comparison purpose. Scoring identity is separate: raw
artifact, scorer/gates/configuration, reference and chain-mapping hashes. Validate
all applicable receipts and artifacts before reuse; rescore compatible raw
predictions only when needed. Do not re-run completed CPU scoring after a lost
acknowledgement. Persist the full proposal/RNG manifest before dispatch, keep
bookkeeping idempotent, preserve all attempt states and use the shared durable
cache. Arm names, capacities and search RNG do not create new prediction work;
identical founders and repeated offspring must share compatible predictions.
