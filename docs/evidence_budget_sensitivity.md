# Evidence budget sensitivity on the frozen adaptive-SPARQL ranked pool

## Decision based on the completed experiments

The earlier original 40-question evaluations (historical proxy rubric)
and 20-question pilot evaluations (different KG and rubric) are not
directly comparable to the V6.3 25-question frozen benchmark. The old 40
graph-only run scored 92.5% on its historical end-to-end proxy, vs 90%
hybrid. Pilot enrichment increased seed-anchor recall at 12 from 94.44%
to 100% and selected-source recall from 92.59% to 100%, but the then
judge's exact answers were lower (75% to 65%). This underscores the
difference between retrieval and answer generation.

The V6.3 full runs with the same benchmark and Luna rubric achieved
76% (Python/legacy), 68% (adaptive SPARQL/legacy), and 72%
(adaptive SPARQL/compact) answer accuracy. These are not paired traversal
comparisons: the saved Python and fresh SPARQL plans were exactly equal
for 0/25 questions, and the union of linked seeds was equal for 0/25;
mean per-question seed-set Jaccard was 0.4744. The fixed-input
A/B/C traversal experiment found identical A/B ranking, paths and
shortlists for 25/25, and equal macro reached recall (96.739%) and
legacy shortlist recall (85.435%) in all three arms. Adaptive source
budget exhausted in 47/49 atomic issues. Only two answerable questions
lacked reachable required groups in this archive, however.

The frozen Compact policy raised macro shortlist recall to 91.0145%
(7 missing groups vs Legacy's 12), coverage greedy achieved 89.2029%,
and rank-preserving path coverage matched Compact's recall on every
answerable case but added selection latency and reduced shortlist
precision. Do not choose path_coverage as default.

The paired downstream replay with the archived adaptive SPARQL inputs
gave 64% Legacy and 72% Compact strict accuracy (3 wins/1 loss,
15 both correct, 6 both incorrect); not a conclusive superiority claim
with 25 questions and one stochastic sample per arm. Correctness
(23 answerable) improved from 95.65% to 100%, completeness from 78.55%
to 84.13%; faithfulness fell from 100% (22 graded) to 91.67% (24 graded).
The reference labels and rubric were provisional and the benchmark
has been inspected during development; a held-out benchmark and legal
expert validation remain necessary.

For Compact in this exact frozen pool: 47 expected source groups across
23 answerable questions, 45 reached, 40 shortlisted, 40 selected. These
counts are micro, not the macro-mean recall percentages. Three questions
(M03, M09, M10) have all required groups reached but 5 groups collectively
missing after shortlisting; their counts are 12,15,14 evidence windows, and
costs 11949,11740,11853 against 12000. Two other groups were not reached
(N04 and T04). No Compact shortlist hit the K=20 cap on any of the 25
questions. Mean packed evidence fragment cost was 11724.48 tokens.
This motivates isolating B and K rather than selecting another heuristic.

## Exact, offline factorial sensitivity

This patch adds a diagnostic evaluator and optional budget/cap arms to
the existing paired downstream evaluator. **It does not change any
production policy, traversal algorithm, scorer, generator, judge, prompt,
KG, cache, benchmark, or .env.**

Use the completed traversal report and its checksum-linked details
sidecar, plus the previous evidence comparison report (to verify baseline).
The archived fingerprint, tokenizer/index identity, retrieval settings,
question IDs, frozen inputs, ranked paths and original legacy shortlist
must validate. The previous Compact shortlist source order, missing
groups, token cost and metrics must reproduce exactly (rounding tolerance
only on metrics). The archived original budget/cap are used for replay,
even if .env differs on those two axes. All other retrieval settings
must match.

```bash
python -X utf8 -m evaluation.compare_evidence_budgets \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --replay results/v6_3_traversal_comparison.json \
  --reference results/v6_3_path_coverage_comparison.json \
  --output results/v6_3_budget_sensitivity.json
```

Default budgets are the archived B, ceil(4B/3), ceil(5B/3), and caps are
the archived K and ceil(1.5K). For V6.3 these are 12k, 16k, 20k and 20/30:
six fully crossed matched arms. Optional `--budgets` and
`--candidate-caps` support other experiments; the archived baseline is
always included. `--limit 1` or `--question-id V63-M03` are optional smoke
tests, using a different output filename.

All use the same production Compact shortlist and exact packed JSON
budget accounting. At fixed B, a smaller K gives exactly the prefix of
the largest-K accepted sequence: compute once, derive the prefix and
recheck its packed cost. For clarity, recorded CPU selection time is
per budget at the largest cap, **not** comparable arm-specific latency.
The script makes zero API calls, but the CPU packing checks can take
several minutes on the complete cohort.

For each arm report recall, precision, all-group coverage, MRR,
Candidate@5, actual evidence fragment tokens and counts, matched
improvements/regressions, missing-group reason counts, and exact
first ranked evidence/source positions for each required group.
A candidate skipped during the scan was rejected by the token budget;
candidates after the last accepted item at a binding cap were not visited.
Distinguish not_reached / token_budget_skip / candidate_cap_stop / mixed.
Do not assume recall increases monotonically with B or K:
admission of a previously skipped early candidate can displace a later one.

Gold labels are passed only to post-selection scoring and the separate
**gold-assisted fit witness**. For baseline cases missing reached groups,
this diagnostic tries to construct a compact evidence set covering the
reachable expected groups within the original B/K. Greedy gain per
incremental packed cost considers only actual reached matching evidence.
A success is a concrete feasible source-group packing witness; a failure
is inconclusive, not a proof of impossibility. It is an oracle-style
diagnostic, NOT retrieval, never sent to the generator or judge, never
used to select a production configuration, and never counted in any
arm's performance. Source-group coverage alone does not prove all facts
are present. The reported recall/token Pareto frontier is exploratory
on the development benchmark, not an automatic tuning rule.

## Decide after the retrieval comparison

If a modest budget increase recovers the missing groups without serious
regressions or excessive cost, validate that one configuration with
a controlled paired answer run. Example only (16k, K=20 is NOT a
preselected winner):

```bash
python -X utf8 -m evaluation.compare_end_to_end \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --replay results/v6_3_traversal_comparison.json \
  --reference-rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json \
  --pipeline-provider google --pipeline-model gemini-3.5-flash-lite \
  --judge-provider openai --judge-model gpt-6-luna \
  --baseline-policy compact --challenger-policy compact \
  --baseline-budget 12000 --baseline-cap 20 \
  --challenger-budget 16000 --challenger-cap 20 \
  --output results/v6_3_controlled_compact_budget_pair.json
```

This optional run performs paid downstream model calls, so do not run
before reviewing the offline result. Both arms use the same stored
ranked pool and identical policy/prompt/model; only the budget/cap
explicitly set per arm differ. They are recorded separately in
arm_settings and result keys. Previous CLI usages and defaults are
unchanged. The original archived B/K are always used for preflight and
reconstruction in a budget-pair comparison.

If wider budgets cannot recover the groups and the witness fits, the
next target is ranking/context allocation within the graph-reached
pool, not a new traversal backend. If the group is absent from the pool,
study source expansion/seed coverage separately. If all required groups
are selected but the answer is incomplete, work on issue-complete
generation separately. Confirm the final configuration on held-out
questions, with independent legal review and repeated generation.
