# Ontology-guided adaptive SPARQL traversal (v1)

This is a graph-retrieval alternative, not a replacement of the original
pipeline. The default is still the Python backend. Both backends share the
same frozen ontology profile, graph, concept/edge embeddings, query planner,
concept linking, evidence windows, ranking, selection, answer generator,
citation verification/repair, and evaluator. No new dependencies, external
SPARQL endpoint, index rebuild, or model call is required.

## Enable

Use `--traversal python` for the existing backend and `--traversal sparql`
for the new backend. The flag is independent of `--mode graph_only` in
evaluation. Graph-only means source-text similarity is disabled, not concept
and edge similarity. Do not compare graph_only to hybrid ranking.

Single-question retrieval (no answer generation):

```bash
python -X utf8 main.py "اكتب السؤال هنا" --retrieve-only --debug --evidence-ranking graph_only --traversal sparql
```

The Python API and server use `Settings(traversal_backend="sparql")` or
`TRAVERSAL_BACKEND=sparql` in the environment. The patch does not edit .env.

Evaluation of the existing benchmark with the existing reference judge:

```bash
python -X utf8 -m evaluation.run \
  --benchmark "$(find data -name 'v6_3_legal_benchmark_25.json' -print -quit)" \
  --mode graph_only \
  --traversal sparql \
  --reference-rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json \
  --judge-provider openai \
  --judge-model gpt-6-luna \
  --output results/v6_3_graph_only_25_sparql_luna.json
```

Use a new output file, and retain the archived Python run. To perform a
one-question smoke test add `--question-id V63-M03` and a different output
filename. Keep the pipeline provider/model and KG/profile/index identical
to the baseline. A supplied --traversal flag overrides the environment.

## Algorithm

1. The existing query planner and Weaviate BM25/dense RRF concept linker
   produce seeds for each atomic issue.
2. A request-local SPARQL view executes SELECT queries on the *actual* RDFLib
   graph, batching up to 64 frontier IRIs using VALUES and traversing both
   directions with explicit triple patterns. Existing blank nodes are
   addressed with RDFLib initial bindings. The query retrieves resource
   neighbours, not source-text literal matches.
3. Each returned triple is resolved by its exact stable edge ID against
   the already validated profiled node/edge metadata. This preserves the
   schema-independent classification (including inverse/subproperty
   mappings), directions, and source/semantic roles. It never consults the
   GraphStore's Python adjacency lists. Non-instance triples are filtered.
4. The existing seed score, edge similarity and multiplicative path decay
   stay unchanged. At each expansion, the adaptive frontier reserves one
   high-ranked path per represented seed while preferring unseen destinations
   if available; remaining capacity prefers distinct destinations and then
   the original score order. For a beam smaller than the number of seeds,
   the strongest represented seeds have priority. Every retained path is
   an actual asserted chain. Cycles remain excluded. Legal dependency
   frontiers use the same diversity principle and existing directional roles.
   Existing hop/edge/dependency/source limits and handling of partial
   frontiers stay fixed. This is a bounded path-diversity
   policy, **not** an LLM-based completeness oracle or unconstrained
   adaptive-depth agent; stopping is when the frontier runs out or a cap
   is reached.
5. Evidence anchors, legal dependencies, structural children/parents,
   legal qualifying siblings and references are all discovered through
   SPARQL. The existing restrictions against jumping from a child through
   a law container to every unrelated sibling remain. Original text is
   read only from graph-reached evidence records with unchanged offsets.
   Source-text retrieval is never global. The existing evidence ranking,
   shortlist, LLM selection, generation, repair, citations and judge are
   unchanged.
6. Within a request, SPARQL neighbour results are cached by node. The
   current frontier and near-future source states are queried in batches
   to reduce overhead. Prefetching is not evidence admission: a source
   is usable only after the original bounded traversal reaches it.
   SPARQL exceptions propagate; no Python traversal fallback is allowed.

## Diagnostics and reproducibility

- `retrieval.traversal_backend` and `retrieval.traversal_method` identify
  the active backend/version. Evaluation stores the backend in run metadata
  and retrieval_config. Existing Python results lack the new field and
  are understood as Python results.
- Per issue: `sparql_query_count`, `sparql_result_rows`,
  `sparql_query_seconds`, `sparql_cached_nodes`, `sparql_asserted_edges`.
  These report request-local increments for the main retrieval (cache hits
  across issues may report zero). Counts include prefetched nodes, so
  they are not the number of selected or traversed edges. Paired semantic
  ablation retains the existing output and shares the cache.
- Tests compare exact profiled neighbourhoods and same-seed retrieval
  against Python using a non-adaptive SPARQL view (test only), verify
  provenance against real RDF triples, rename ontology terms, exercise
  blank nodes, guard no Python adjacency/no source text search, and check
  fail-closed behaviour and CLI metadata.
- Existing `paths_per_evidence`, budgets, graph fingerprint and index
  identity remain unchanged. The adaptive policy can change which paths
  survive; a backend-only parity test is not evidence of improved accuracy.
  A full live run compares the new combined traversal policy with the
  old baseline, not the SPARQL language alone. The existing LLM planner and
  answer model may vary between runs; for strict causal evaluation use a
  frozen plan/seed comparison separately. No benchmark/gold is read by
  traversal at runtime.
