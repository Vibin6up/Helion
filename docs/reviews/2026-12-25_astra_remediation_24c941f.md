# Engineering appendix | Gemini implementation plan

Read with [the decision memo](HELION-REVIEW-24c941f.md). The source links pin the reviewed revisions. If either branch moves, check the affected functions and receipts against those pins before applying a finding. This plan proposes new evaluations alongside the frozen records. The proposed tests and decision rules have not been run or adopted.

## First actions

1. Add a dated erratum in each project, link it from the affected table rows and preserve the old artifacts and scores. Add the source revision, evaluation revision and result path to every replacement. Keep n035 and n036 separate.
2. Open separate changes for measurement fixes and for algorithm changes. Record the existing harness failing the new invariants before changing it. Give corrected experiments new identifiers. A change in scoring starts a new series.
3. Run cheap dataset and scorer checks first. Get independent review of the revised evaluation before generating fresh evidence. The handoff only covers review and proposed implementation. It grants no approval to train, run live experiments, alter Hermes, change access, publish or merge.
4. Return a table of findings resolved, still open, or superseded. For each, give the exact diff, failing and passing check, artifact and the narrowest claim still supported.

## A. The next decisive test for Path B

**Question.** Can a frozen model use a newly written fact, through a real retrieval path, to answer a question it has never seen? Advance to a larger model only if it follows new edits, depends on the right evidence, and beats simple controls under the same constraints.

**Why n036 matters.** The [orthogonal keys](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/path_b_tier3_collapse_control.py#L80-L90) make the delta-rule matrix a clean way to isolate the reader. The [intervention](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/path_b_tier3_collapse_control.py#L138-L153) scores a cyclic shift twice, once against the original answer and once against the supplied vector's answer. The second score distinguishes following the vector from simply failing when it changes. The [Q-Latent paper](https://arxiv.org/html/2612.26220v1) motivated a useful control. Its authors studied recurrent latent positions. Helion tests a residual adapter with external inputs. Attribute these local criteria to Helion.

**What the existing test permits.** A table mapping each of the 16 vectors to its trained target can score perfectly on matching and swapped targets without reading the room. The reference script demonstrates this with indices. In real retrieval a wrong vector can be harmful. Measure obedience to a supplied vector separately from correct refusal of irrelevant evidence.

### A1. Make both the question and the memory necessary

- Define an episode with two independently randomized attributes. Ask two different questions of the same record, with different answers. Hold the question constant and change just one attribute. Require the affected answer to change and the other to stay fixed. Balance answer frequencies and shuffle record order. A vector-only decoder cannot resolve the first contrast and a prompt-only decoder cannot resolve the second.
- Train the adapter on a development set, then freeze the model, adapter, text encoder, router and thresholds. Write fresh facts **after** freezing. Use a consistent, decodable value representation across splits. An arbitrary new random vector has no learnable relation to a new answer unless an explicit decoding convention exists.
- Split entity IDs, fact assignments and paraphrase families before sampling. Separate familiar facts in new wording, new bindings of familiar values, novel entities and compositional questions. Report each stratum. Keep all variants of an episode together. Exclude answers, record IDs, channel IDs and expected indices from query features.
- Run the real public text-to-key, retrieval and value path. Score route top-1, supporting record in top-k, conditional answer accuracy given a hit, and full-answer accuracy over all requests, including misses, timeouts and abstentions. Count complete normalized strings and structured outputs. Retain first-token scores only as diagnostics.
- Replay a correction, unrelated inserts, deletion and cold restart. Check stale answers, unrelated-fact drift, abstention on misses and whether a wrong but similar memory overrides the question. Keep the synthetic test isolated from the real memory daemon.

| Control | Failure it can reveal |
|---|---|
| Prompt only, hook bypassed | Existing knowledge or answer priors |
| Actual zero vector through a trained adapter | Nonzero output or residual bias when no memory is present |
| Global mean and norm-matched constant | A generic direction or magnitude explaining the gain |
| Several seeded derangements, including close distractors | Dependence on the right association |
| Vector alone, prompt masked | Ignoring the question |
| Correct supplied vector | Reader ceiling with routing removed |
| Real retrieval, same model | Cost and quality of the full path |
| Direct dictionary, cosine retrieval and text RAG | Whether the learned interface earns its complexity |

**Predeclare the decision.** Pick a primary endpoint such as paired full-answer correctness on fresh bindings. Before seeing the held-out data, set a useful effect size, tolerable degradation on unrelated answers and an end-to-end latency budget. Estimate sample size from an independent pilot. Require evidence of improvement over the strongest matched simple baseline, or preserved quality plus a predeclared cost advantage. Report paired confidence intervals clustered by independent episode or entity, per-seed variability and absolute counts. All paraphrases of one episode share a cluster. Treat the 48 current observations as repeated measurements, not 48 independent replications.

### A2. Strengthen the verification script

- **Confirmed by CPU probe.** [The current gate](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/helion/qwen_sidecar.py#L142-L151) still accepts the reported aggregate if the swapped-target score alone is set to zero. It gates mean, shuffle, cosine, drift and matched accuracy. If the claim includes following the supplied vector, add a separately named requirement for that outcome. Keep the original decision function available for historical replay.
- **Source inspection.** [The receipt test](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/tests/test_n036_suite.py#L63-L74) checks the aggregate and skips on a missing artifact. Add a release check that requires the named artifact, expected seed IDs exactly once, denominators, finite and bounded fields, matching aggregate and per-seed verdicts, and success of the required original negative control as a failure detector. Test a missing seed, duplicated record, corrupt total, passing aggregate with a failing seed, and a missing file. Preserve optional skips for lightweight developer tests.
- **Source inspection.** [The two arms](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/path_b_tier3_collapse_control.py#L220-L248) differ in prompt pairing, bias, diversity loss and 480 versus 640 updates. Report the effect of the bundle. To assign credit, match update counts and data order, then isolate the three factors with paired seeds. Record compute as well as steps.
- **Source inspection and CPU probe.** [The drift check](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/path_b_tier3_collapse_control.py#L126-L136) disables the hook delta on one input. The [bias-free module](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/helion/qwen_sidecar.py#L68-L79) did output exactly zero for zero input with a nonzero gate in a CPU check. Also exercise a trained checkpoint with the hook active on zeros, near-zero, missing and unrelated reads. Compare logits, answer changes and tool selection across a held-out suite. Removing biases alone cannot ensure varied responses to nonzero inputs.
- **Reproducibility.** [The older six-item runner](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/path_b_qwen_sidecar.py#L217-L235) now inherits the bias-free default. The [existing receipt](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/results/path_b/path_b_qwen_sidecar.json#L25-L37) records 542,977 parameters and lacks the later gate field. Pin the legacy command to its original revision. Record the 540,673-parameter revised architecture separately. Geometry, rank and vector norms are diagnostics. A concentrated or diverse direction alone never establishes recall.

## B. Repair the learning claim

### B1. Replace the leaky split, preserve the positive control

**Reproduced.** [P4 generator](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/p4_rsi_closed_loop.py#L110-L139). Subject index, verb index, object index and polarity repeat every ten cases. Cycling seeds does not change the split. A minimal fix is to enumerate valid combinations, partition them by a named generalization axis, then sample within each partition. Generate a manifest of unique pair counts, source groups and overlap across the union of training cycles, replay and evaluation. Fail if a supposedly new pair exists in any previous exposure. Add a regression fixture for the historical generator that must flag 50/50 overlaps. Require enough unique examples per split and balanced labels. Shuffle candidate order.

**Source inspection.** [P4 initialization](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/p4_rsi_closed_loop.py#L209-L239) loads the same base checkpoint per seed. All generated teaching examples enter the loop regardless of whether the model originally failed them. [Cycle scoring](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/p4_rsi_closed_loop.py#L244-L291) reports the final cycle in the transfer summary, despite a nearby first-cycle comment. Label repetitions as adaptation seeds and report cycle one and cycle five distinctly. Publish a transition table of previously correct, newly correct, regressed and persistently wrong items.

### B2. Find out which component earned the gain

| Arm | Treatment | Question |
|---|---|---|
| A | Frozen base, no read | What does the base know? |
| B | Frozen base, real reads | Does retrieval alone help? |
| C | Same optimizer, direct verified correction replay, reads off | How much does supervised replay explain? |
| D | Actual accepted memory records drive consolidation, reads off | Does the memory pipeline add transfer beyond C? |
| E | Same as D with correct reads enabled | Are the benefits additive? |
| F | Same as D with shuffled associations, plus an empty-store control | Does correct binding matter? |

Use identical feedback opportunities, base weights, update budgets and held-out items. Report both offered and accepted corrections. Log record lineage from admission through consolidation to a specific update. Make the no-read test start from saved weights in a new process with an empty ephemeral store and no correction buffer. Verify zero retrieval calls. Keep the oracle as a separately labeled ceiling. A transferable benefit requires D to beat A on genuinely unseen examples. Attribute an incremental benefit to the Solis path only if D also beats C within the frozen comparison. If C ties D, the simpler replay path deserves credit.

**Retention.** [P4.3](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/p4_rsi_closed_loop.py#L342-L385) uses direct bank reads at first, then trains a linear head on the original key-label arrays. The final score answers a different question. Keep the head as a capacity control. Score the same answer path at each horizon, including delayed recall after intervening writes, after restart and after explicit correction. Report untouched facts and false answers on absent facts. For deletion, distinguish record removal, suppression in the read path and influence retained in model weights. Do not claim model unlearning from a bank edit.

## C. Test the memory system rather than the address book

**C1 · Multi-channel capacity.** [P3.1b](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/p3_solis_multich_1000.py#L83-L155) is a useful stress test of storage at a known address. The harness refreshes from exact stored entries, reads the assigned channel and reuses the original key. The delayed cohort includes surviving records created before turn 500, some with more recent overwrites. A repeated ID can count multiple times in the overwrite metric. Erasure is checked immediately.

- Publish known-address recall, router accuracy and question-only recall separately. Compare the real router with a shuffled router and a correct-address oracle. Hide the ledger and the channel ID at read time. Measure packed and high-precision reads separately.
- Measure delay from last write, declare survivors, count deletions separately, report both distinct facts and edit events. Query the original and paraphrases after later compaction and cold restart. Include correlated and near-duplicate keys.
- [The operator-norm trial](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/p3_solis_multich_1000.py#L157-L194) constructs a separate 32-key sequence. The norm change belongs to that probe. Verify the proposed update actually runs on the 1,000-event stream before attributing its retention to that mechanism. Report full bytes including the ledger, indices, reserved capacity, packed and working copies. A footprint that fits in L2 does not establish residence under contention.

**C2 · Fair baselines.** [PlainVectorRAG](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/helion/qwen_sidecar.py#L32-L57) is a useful intentionally weak comparator. My CPU check reproduced the old label winning an identical-key append tie. [Tier 1](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/path_b_qwen_sidecar.py#L60-L133) additionally gives the two systems different editing, admission, erasure and abstention behavior. Add a keyed upsert store and a cosine index with identical trust policy, versioned replacement, deletion by ID and thresholds selected on held-out calibration data. Measure admission, wrong-answer rate after a write, residual deleted content, false refusals and unrelated damage for every arm on the same prompts. A returned neighbor by itself says nothing about deleted content. Report retrieval and full-system costs.

**C3 · Proxy tasks.** Keep the original [MQAR](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/p1_extrap_and_factorization.py#L273-L316) as an orthogonal-subspace microbenchmark. Add correlated distractors, identical inputs and real baselines. Compare with direct key search and a minimal delta matrix. [F3-B](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/f3_showdown.py#L251-L279) writes 16 random labels on orthogonal directions and tests noisy copies using the correct channel. Rename it noisy associative adaptation. A new-rule experiment needs a latent rule shared by disjoint train/test entities. Provide matched router information and synchronized timing.

**C4 · Entity QA.** The [two-seed result](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/results/p1/p1_s2_3m_solis_entity_qa.json#L1-L19) is particularly useful because the team disclosed a negative. S2 scored 54%, cosine-only 63%, GPT 67% and all tested additive combinations 54%. The [reader](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/p1_entity_solis_eval.py#L96-L125) embeds each sentence as both key and value. Compare with direct sentence cosine and query-only scoring. Inspect paired disagreements and score margins. Select any scaling or fusion weights on development items, then lock them. Identical aggregate scores can conceal different errors. Keep the +9 points attached to the alternate readout until fusion improves on held-out data.

## D. Solis-specific findings

**D1 · Name the benchmark by what it scores.** The [summary](https://github.com/Vibin6up/Solis/blob/fb580899dd1ec847d58b7235bf784e0b571e476a/README.md#L132-L137) should distinguish four-way noisy-cue recall from ARC grid solving. The [reversed sweep](https://github.com/Vibin6up/Solis/blob/fb580899dd1ec847d58b7235bf784e0b571e476a/benchmarks/continual_arc_runner.py#L173-L185) reverses the ordering of systems, leaving task order unchanged. The [MLP comparison](https://github.com/Vibin6up/Solis/blob/fb580899dd1ec847d58b7235bf784e0b571e476a/benchmarks/ablation_matrix_bench.py#L525-L585) uses the same generator and Adam under an SGD label. Preserve historical field names with a glossary and link the correct ablation receipt for the MLP. For a new grid task, derive representations from input grids and demonstrations alone, decode the transformed grid, and compare its complete contents. A deliberately incorrect transformation must change the measured outcome. Balance task permutations and publish the per-task learning matrix and worst forgetting alongside the mean.

**D2 · Preserve the useful formal scope.** [W01–W03](https://github.com/Vibin6up/Solis/blob/fb580899dd1ec847d58b7235bf784e0b571e476a/benchmarks/structural_transfer_bench.py#L93-L147) matches perturbed trajectories from a small vocabulary. Call that invariance to controlled transformations. For a transfer claim, hold out independent constructions and test selection and application with distractors. Identify precisely which proposition each Lean proof establishes, and separately test the link to finite-precision code. The [fast battery](https://github.com/Vibin6up/Solis/blob/fb580899dd1ec847d58b7235bf784e0b571e476a/benchmarks/regression_battery.py#L145-L174) checks source markers and a lock when present. It records a missing lock as a success. Report unavailable verification explicitly and require the lock and actual proof-build evidence for a verified release. Keep the inexpensive developer smoke test.

**D3 · Measure the deployed design separately.** The [reference daemon](https://github.com/Vibin6up/Solis/blob/fb580899dd1ec847d58b7235bf784e0b571e476a/localrsi/daemon/solisd.py#L544-L591) refines a cue, filters active records by domain and ranks normalized keys. It materializes a tensor from eligible keys during the query. Benchmark plain normalized-key search versus refinement on the same candidates. Record p50/p95/p99, miss rate, timeout rate, cold reload and concurrent sleep at representative sizes. Profile before introducing a cached matrix. Invalidate it on changes, particularly deletion and domain changes.

The [public example](https://github.com/Vibin6up/Solis/blob/fb580899dd1ec847d58b7235bf784e0b571e476a/examples/sidecar_client/solis_sidecar_client.py#L291-L326) uses mode, successful retrieval and deduplicated matches for injection. It records phase variance and Lyapunov values. A claim that confidence gates injection would require explicit criteria and tests for missing, nonfinite or ambiguous signals. Compare risk versus coverage before using these metrics as confidence. The client deadline bounds socket operations. Measure total call latency separately. This review makes no claim about a private gateway's configuration.

**D4 · Integration boundary.** [Helion’s bank](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/helion/solis_bank.py#L1-L9) implements related mathematics separately. [The lab bot](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/discord_lab.py#L147-L166) writes new records to channel zero and produces a numerical class from the bank. Constructing the adapter at [initialization](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/discord_lab.py#L65-L82) does not put it in the answer path. Publish a component diagram and parity fixtures between implementations where equations, dimension and precision agree. Trace a synthetic question through the real read, hook invocation, generation and answer scoring before describing full integration. Keep the current dry runs as label-level tests.

## E. Systems evidence, calibration and release quality

**E1 · Hardware.** The [spill, byte-budget and numerical parity tests](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/tests/test_f1_kernels.py#L23-L69) are good examples of falsifiable engineering claims. Separate the [kernel inventory](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/README.md#L5-L13) by revision, target, precision and specialization. Resolve the 9/9 versus 11/11 wording and pin compiler and flags. Say that the design stages weights in shared memory and keeps intermediate state on chip. Aggregate DRAM bytes close to a modelled floor cannot prove the absence of every internal L2 access or that all instructions are register-only.

The F1 ratio compares equal packed budgets. The adjacent quality results use a different K. Show time, energy and task quality for the **same** weights, K and stopping policy. Report single-stream p50/p95 and throughput separately, include command dispatch, memory routing, transfer and preprocessing on the application path, and identify warm versus cold conditions. Keep Othello comparisons explicit about training budgets, simulations, colors and game counts. [The MCTS table](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/RESULTS.md#L25) already discloses unequal simulations and an undertrained opponent. Equal search budget and equal elapsed time answer different questions. Preserve both. For the [wall-clock loop](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/f3_showdown.py#L292-L303), verify completed GPU time and report overshoot as well as steps queued.

**E2 · Abstention.** [A2b](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/results/g3/g3_live_s2_fix_a2b.json#L1-L11) reports 48/50 in-distribution answers and 46/50 out-of-distribution refusals. Answer rate measures coverage. Add correctness conditional on answering, costly false positives and false refusals by category. Keep final test families separate across revisions. [Calibration data](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/g3_live_s2_dryrun.py#L76-L88) include multiple prefixes from a source line. Assign source groups before slicing and log actual fit/calibration/evaluation counts per length bucket. The [score threshold](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/helion/english_lm.py#L1139-L1165) uses interpolated quantiles and a small-sample fallback that reuses fit data. For an exact finite-sample split-conformal claim, independently calibrate and take the appropriate order statistic with an explicit boundary convention. Label undersized buckets heuristic until validated. Require a unit test on known score arrays. The separate [embedding comparison](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/benchmarks/path_b_qwen_sidecar.py#L158-L208) has eight paraphrases. Its 62.5% versus 50% is five hits versus four. Expand the bank and include plausible in-domain distractors before choosing an encoder.

**E3 · Reproducibility.** The [blanket three-seed statement](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/RESULTS.md#L1-L3) conflicts with the two-seed pilot and individual traces. Label independent checkpoints, repeated measurements and sample sizes separately. The 37 ledger records have no missing parent IDs, but the first two lack a Git revision. [Appending JSONL](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/helion/dag.py#L45-L56) is useful lineage. It cannot by itself establish immutability. Preserve historical unknowns. Require a content-addressed manifest per new run with source and scorer revisions, tree state, exact command, dependencies, precision, public dataset and checkpoint hashes, configuration, seeds, grouping, thresholds, failure status and output digests. Keep private data and machine details out of public artifacts.

The [Solis prediction digest](https://github.com/Vibin6up/Solis/blob/fb580899dd1ec847d58b7235bf784e0b571e476a/benchmarks/ablation_matrix_bench.py#L174-L176) recomputed correctly. This shows consistency with the receipt. To document chronology, preserve a dated, independently inspectable commit of the prediction, metric code and thresholds before a new run. Record changes as amendments. Add a clean install smoke test for the paths in the review. [The package metadata](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/pyproject.toml#L1-L17) lists torch and NumPy, while [the English path](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/helion/english_lm.py#L1-L40) imports tokenizers. Declare tested extras for the language and Qwen paths. Point reproduction commands at fresh output directories instead of [original result paths](https://github.com/Vibin6up/Helion/blob/24c941f91cf91fbe943df821bdb7c20e3e05e909/README.md#L41-L50).

## F. Suggested edits and order of work

| Priority | Change to deliver | Acceptance evidence |
|---|---|---|
| P0 | Dated scope correction in both READMEs and Helion RESULTS | Every headline links to the correct revision, denominator and control. Preserve n035, n036 and their negative outcomes. |
| P0 | Independent split, oracle and scoring checks | The old fixture flags 50 overlaps. A missing memory cannot earn automatic credit. A constant grid transform fails the grid evaluation. |
| P0 | Receipt validator and cost-matched controls | Reject missing seeds and contradictory summaries. Report both direct replay and the strongest simple store with symmetric scoring. |
| P1 | Frozen reader integrated with real retrieval | Paired full answers, per-stage failure counts, unseen bindings, overwrites, missing evidence, deletion and restart. |
| P1 | Actual learning and delayed recall | Held-out transfer under no reads, direct replay comparator, last-write ages, router errors and retention across independent checkpoints. |
| P2 | Performance and deployment decision | Matched quality, latency and energy curves plus an independent recheck. Keep small-model and production claims separate. |

### Suggested public wording

> **Helion.** On a frozen Qwen3-1.7B, a counterfactually trained adapter followed the supplied memory vector in a controlled 16-association test across three seeds. Rotating the readout changed predictions to the corresponding first token in all 48 observations. The experiment supplies memory addresses. Retrieval from novel questions and transfer to new bindings remain open.
>
> **P4 correction.** The original generator repeats ten distinct sentence pairs across training and test. The measured 20% to 90% change describes improvement on previously seen items. We are retaining the original result with that scope and evaluating unseen transfer separately.
>
> **Solis.** Our four-task continual-memory benchmark measures retention of correlated cues under noise. Grid transformations currently check shape only. The reported score describes associative classification. Generalization to new grid problems requires a separate output-grid evaluation.

## G. Independent reproduction

The [reproducer](helion_check_24c941f.py) identifies all 39 reviewed inputs by SHA-256. Run it from the folder containing the script. Supply paths to clean snapshots at the revisions in the memo. To extract them from local clones that already contain the commits, use a fresh directory. The original repositories remain untouched.

```bash
set -eu
set -o pipefail
base="$(mktemp -d)"
mkdir "$base/H" "$base/S"
git -C "$HELION_CLONE" archive 24c941f91cf91fbe943df821bdb7c20e3e05e909 | tar -xC "$base/H"
git -C "$SOLIS_CLONE" archive fb580899dd1ec847d58b7235bf784e0b571e476a | tar -xC "$base/S"
python3 helion_check_24c941f.py "$base/H" "$base/S"
# Optional CPU probes in an environment with the projects' dependencies
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 helion_check_24c941f.py "$base/H" "$base/S" --cpu
```

Set `HELION_CLONE` and `SOLIS_CLONE` to those local clone paths first. Default mode parses records, checks digests and evaluates the two pinned pure functions. The CPU mode also imports the archived modules, reconstructs the pairing schedule and probes cue invariance, tie behavior and the zero response. Recorded environment used Python 3.14, torch 2.15.0+cu132, NumPy 2.5.5, with CUDA hidden. Minor dependency differences can change seeded schedules. No model checkpoint is required.

To repeat the focused repository tests use a disposable home, a short temporary path with Unix sockets available and an interpreter with the tested dependencies. These checks are separate from the historical audit.

```bash
mkdir "$base/work"
export HOME="$base/work" TMPDIR="$base/work" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
(cd "$base/H" && python3 -m pytest -p no:cacheprovider -q -rs tests/test_n036_suite.py)
(cd "$base/S" && python3 -m pytest -p no:cacheprovider -q -rs \
  tests/test_v101_sidecar_polish.py tests/test_nullspace_mitosis.py \
  -k 'not lean_theorems_verified' --basetemp="$base/work/t")
```

The original Solis checks required a retry with installed torch on the interpreter path and permission for temporary local sockets. No production daemon was used. An absent CUDA checkpoint skips the lab dry run. Run Lean separately before asserting proof reproduction. The old and proposed tests have distinct purposes. A successful audit replay means the historical inputs and observations agree. It does not certify the corrected system.
