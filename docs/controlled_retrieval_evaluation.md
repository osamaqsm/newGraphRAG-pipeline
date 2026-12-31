# Readable benchmark reports and frozen A/B/C traversal comparison

Prerequisite: the previous SPARQL traversal patch is installed. Python and
SPARQL production traversal, ranking, selection, generation, KG, index,
judge, prompts, and benchmark records are unchanged.

## Readable full-pipeline results

The default output of `evaluation.run` now follows the grouped layout:
run metadata, pipeline_models, frozen_comparison_settings, benchmark,
summary (retrieval, generation, by_test_type, counts, latency and tokens),
and a brief result per question with answer, reference answer where
present, source lists, missing gold source-group indexes (1-based),
citation quotes, metrics and judge reason where available.

Every run also saves **the original full-schema output** to
`<output-stem>.details.json`, including complete path evidence, debug
records, judge payload/response and all historical metrics. Store the two
files together. The compact report records the SHA-256 of the full sidecar.
Use the full sidecar as input to old rejudge/provenance/analysis tools.
The output checkpoint is updated after each question; automatic resume of
evaluation.run is **not** implemented. Existing output files are protected
from overwrite. For the old single-file schema explicitly request
`--results-format full`. All scoring functions and denominators are
unchanged; no new model calls are introduced by formatting.

Example (new names, not overwriting archived results):

```bash
python -X utf8 -m evaluation.run \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --mode graph_only --traversal sparql \
  --reference-rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json \
  --judge-provider openai --judge-model gpt-6-luna \
  --output results/v6_3_sparql_readable.json
```

Convert an old full archived run to the same schema at zero model cost:

```bash
python -X utf8 -m evaluation.result_format \
  --input results/v6_3_graph_only_25_luna.json \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --output results/v6_3_python_readable.json
```

## Paired A/B/C (retrieval only)

```bash
python -X utf8 -m evaluation.compare_traversal \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --replay results/v6_3_graph_only_25_luna.json \
  --output results/v6_3_traversal_comparison.json
```

A compact report with its valid full sidecar may also be used as --replay.
Add `--limit 1` or `--question-id V63-M06` for a smoke test, using a
different output name. The graph and profile must already be prepared, and
the original vector cache must be present. No Weaviate process is needed
for replay, because seed URIs and scores are already saved. No cache
rebuild or new data upload is performed. OpenAI query embeddings are still
called (once per question for all its atomic issues); zero query-planning,
concept-linking, LLM evidence-selection, answer-generation or judge calls.
The archived query vectors were not stored, so query embeddings are
recomputed; these exact same vectors are used in all three methods
and recorded in the full audit.

- A_python: original Python traversal and original score-ordered frontier.
- B_sparql: actual SPARQL queries and the original score-ordered frontier.
- C_adaptive_sparql: actual SPARQL queries and the adaptive frontier.

Frozen plan, seed ordering/scores, query vectors, graph/profile, cached
edge vectors, ranking, shortlist, graph-only mode and all budgets shared.
Archive benchmark hash, KG fingerprint, query identity, embedding model
and retrieval settings must match; invalid archive seeds/issue IDs fail
before embedding requests. The raw audit records inputs and the ranked
paths with source IDs, scores, provenance checks and full shortlist traces.
Gold source groups are consulted only to score outputs after retrieval.
No source text search, no backend fallback; per-method failures are
recorded. Comparative averages use complete matching triples only; the
report counts excluded/failed pairs. Empty gold groups have null retrieval
metrics. The three stages are:
- reached: all unique graph-reached source URIs (before shortlist);
- candidate_at_5: first five distinct shortlisted URIs;
- shortlist: context-budget-limited candidates before LLM selection.

This separates graph discovery from shortlist/ranking losses. A/B reports
exact ranked path/score and shortlist parity; B/C measures the frontier
policy with a shared SPARQL engine. No answer accuracy/faithfulness or
selected-evidence metrics are claimed in this retrieval-only experiment.
Latency includes traversal, rank and shortlist once each, excludes query
embedding and validation; fixed method order/caching make timing descriptive.

Use the controlled result to choose the next SPARQL development change.
Do not tune on gold labels inside retrieval. This patch deliberately does
not change scoring or attempt to raise the traversal budget before the
paired experiment. The two original production modes remain selectable.
