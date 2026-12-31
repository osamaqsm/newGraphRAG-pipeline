# Source-aware graph-constrained evidence ranking

## Evidence for changing this stage

The completed V6.3 budget comparison used the identical adaptive SPARQL
candidate pool on all 25 questions. The baseline (12,000 tokens, 20
evidence units) reached 45 of 47 gold source groups but shortlisted 40.
Only two groups never reached the pool. The other five were skipped after
the original ordering filled the token budget. Raising B to 16,000 had no
recall improvement; 20,000 and cap 30 improved one question, from 91.0145%
to 93.9130% macro recall, while mean context tokens grew from 11,724.48
to 19,145.48 (+63.3%) and precision fell from 19.3935% to 12.8584%.

On three multi-source questions, the separate gold-assisted fit diagnostic
found feasible source-group coverage witnesses with 2,521 / 2,545 / 2,641
tokens. These are oracle-style diagnostic witnesses, not retrieval results,
not complete-fact guarantees, and not inputs to this new ranking.

The old rank_and_merge method scores each evidence window using a maximum
path score for an issue, runs graph-score RRF, reserves a best candidate and
reached dependency per issue, then round-robins the per-issue lists. Window
multiplicity and rank ties can crowd a small shortlist. The new method changes
ordering only. Some absent groups were late even by distinct source rank, so
diversity by itself is not assumed sufficient.

## Three explicitly distinguished arms

- **original**: exact previous order and Compact shortlist. Default unchanged.
- **source_graph**: source-wise graph scores, distinct-seed support, and
  balanced source/window ordering. No source text similarity.
- **source_hybrid**: the same source-wise scheme, adding local BM25 over the
  *already reached* evidence windows for each atomic issue. No global search,
  no source-text embedding, no new index, no new model calls. Not a pure
  graph-only ranking; report it as graph-constrained hybrid.

Per issue i and actual RDF source URI s (not article-number strings):

G_i(s) = max_{e from s and reached for i} g_i(e), where g is the existing
path score from graph retrieval.

H(s) = sum_{seed z} max_{retained paths p from z to s} score(p), across
the reached windows of s. Repeated windows/paths from the same seed cannot
inflate H. The retained paths are merged across issues; H is deliberately
a global source-support prior, not an issue-specific path score or proof
of relevance. H can favor broadly connected sources, which is why the
comparison rather than an accuracy claim is necessary.

Use tie-aware reciprocal rank fusion (existing RRF k; equal rank votes,
not probability/calibrated confidence):

R_i(s) = 1/(k+rank(G_i(s))) + 1/(k+rank(H(s))).

H contributes only if positive. If no H exists for an entire pool, ranking
reduces to G. Exact score ties have equal competition ranks.

For source_hybrid, compute BM25 against issue.lexical_query using only
the text of the archived/reached windows attached to that issue. Aggregate
L_i(s) = max BM25(e) for windows of that source. Fuse the ranking by
R_i with L_i using the same RRF k, equal votes, positive lexical scores
only. Zero lexical overlap does not change the graph order. Within each
source, graph-only uses descending g; hybrid fuses g and positive BM25
ranks among that source's windows. BM25 uses the project's existing
Unicode normalization; lexical morphology/paraphrases can still fail.
Scores rounded to 12 decimals only to stabilize lexical tie decisions.

If a source is at position r and its window at within-source position w,
schedule by increasing r*w, with earlier w first on a tie. This
softly delays repetitions without forbidding additional windows or
collapsing different URIs that happen to be related. Keep one leading
candidate and a reached dependency candidate per represented issue as in
the old architecture, then round-robin across issues, skipping already
emitted IDs. No new legal thresholds, law names, article IDs, source URI
patterns, gold-based tuning or domain-specific keywords.

This creates a **full permutation** of the exact input candidates. No
evidence, issue flags, original text, path or score is rewritten or added.
Every arm then runs the existing Compact ordered packing and identical
B/K. Any change in shortlist is caused by the new ordering, not a changed
budget, traversal, or packer.

## Offline matched test (run this first)

From the project directory after installing this patch:

~~~bash
python -X utf8 -m pytest -q
python -X utf8 -m evaluation.compare_evidence_ranking \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --replay results/v6_3_traversal_comparison.json \
  --reference results/v6_3_budget_sensitivity.json \
  --output results/v6_3_evidence_ranking_comparison.json
~~~

Uses the existing traversal report + linked checksum-verified details
sidecar and prior budget sensitivity report (exact ID/order verification).
No model/API calls, Weaviate, fresh SPARQL queries, token charges, reindex
or preparation. KG/profile fingerprints, index identity and archived
settings must match. All arms use the archived B/K and plan/path/seed pool.
The reference report is optional for other datasets, but recommended.
The compact report gives per-arm retrieval and paired differences,
including source ranks, recovered/lost groups, precision, recall, full
group coverage and actual packed tokens. The detail sidecar records each
final evidence permutation, per-issue source rank components, unchanged
shortlist IDs and packed fragment checksum. ranked_source_at_5 measures
first five distinct sources *before* packing; candidate_at_5 retains the
prior convention of first five distinct shortlisted sources. Gold is
used only after real ranking and packing for scoring.

Optional --limit 1 or --question-id can be used with a separate output.
Review all 25 results (not just the three diagnosed failures); check new
losses as well as gains. Do not claim answer improvement from retrieval
metrics. The 25 questions have already informed method design; confirm
final choices on held-out questions and independent legal review.

## Production options and separate controlled answer experiment

Old invocations and defaults still work. To use the new graph-only ordering:

~~~bash
python main.py "your question" --traversal sparql --evidence-ranking graph_only --evidence-policy compact --evidence-ordering source_graph
~~~

To use graph-constrained hybrid (the graph_only flag here controls
**upstream source discovery**, not the final ranking):

~~~bash
python main.py "your question" --traversal sparql --evidence-ranking graph_only --evidence-policy compact --evidence-ordering source_hybrid
~~~

The result explicitly reports both ordering and source-text use.
Full benchmark CLI uses --mode graph_only --evidence-ordering source_graph
for pure graph ranking, or --mode graph_constrained_hybrid for local
BM25; both default to compact packing when selected. Revert with
--evidence-ordering original (and choose the original mode/policy).

Do not run a paid answer comparison before reading the offline results.
An example comparing Original with source_hybrid, not a preselected winner:

~~~bash
python -X utf8 -m evaluation.compare_end_to_end \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --replay results/v6_3_traversal_comparison.json \
  --reference-rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json \
  --pipeline-provider google --pipeline-model gemini-3.5-flash-lite \
  --judge-provider openai --judge-model gpt-6-luna \
  --baseline-policy compact --challenger-policy compact \
  --baseline-ordering original --challenger-ordering source_hybrid \
  --output results/v6_3_controlled_source_ranking_pair.json
~~~

Both arms consume the same pool, budget, prompts, judge and models; only
ordering varies. The hybrid arm uses lexical scoring of reached sources
and is explicitly identified. The earlier options for budget and policy
comparisons remain intact. No settings in .env are overwritten.
