# Paired semantic enrichment ablation (alternative labels)

This is an additive experiment for LegalGraphRAG v1.1 after the graph-only v2
and reliability patches. No production file, .env, ontology, TTL, profile,
original vector cache, existing Weaviate collection or previous result is edited.

## Scope and controls

This is specifically an **alternative-label concept-index ablation**. It removes
literal SKOS altLabel assertions on semantic entities from a temporary RDF copy
used only to create the experimental concept descriptors. Primary labels,
descriptions, actual relations and legal source links stay intact. An alias used
as a display label in the descriptive relation context must not leak back through
that context; descriptors are therefore rebuilt rather than string-replaced.
The actual retrieval/generation GraphStore stays unmodified for both arms.
This does not isolate all enrichment (e.g. descriptions, added concept nodes,
or synonym information already present in primary labels/descriptions).

Only changed concept descriptor embeddings are recomputed with the same embedding
model; unchanged concept, edge, and evidence vectors are reused. The ablated
index has a distinct identity and a new Weaviate collection (or in-memory index
when configured). With the same backend, the full arm uses the already prepared
original index. There is no text-only fallback, no direct source-text search, and
no semantic traversal disablement. Both arms run production graph_only retrieval,
selection, generation, verification, optional answer repair and citation validation.
The real graph, traversal vectors, planner settings, budgets, provider, model and
fact judge are kept fixed. Query planning and query embedding happen once per
question and are replayed identically for both arms; seeds are deliberately free
to change. QA and judge calls are separate and may exhibit provider stochasticity;
the run alternates arm order across questions.

One-time setup uses existing normal prepare artifacts. The experimental vectors
are stored under artifacts/<KG fingerprint>/semantic_enrichment_ablation/<ID>/.
Only the ablated collection is newly created; no reset/delete is performed.
Re-running with a new output filename reuses the ablation vector cache and index
when identities match, but repeats QA calls. There is no automatic resume.

## Run

Keep the exact pilot graph and benchmark from the previous graph-only run.
Use the benchmark's actual location if different from the examples.

```bash
bash apply_semantic_enrichment_ablation.sh
python -X utf8 -m pytest -q
python -m evaluation.semantic_enrichment_ablation --benchmark data/benchmarks/pilot_20_benchmark.json --inspect-only
python -m evaluation.semantic_enrichment_ablation --benchmark data/benchmarks/pilot_20_benchmark.json --judge-provider openai --judge-model gpt-5.4-mini --output results/pilot_20_enrichment_ablation.json
```

Inspect-only loads the existing profile and KG without making provider requests or
building any index. On the supplied pilot, expect 203 semantic concepts, 41 with
altLabel, 68 removed assertions, 54 changed and 149 unchanged descriptors. The
experiment refuses a mismatching benchmark KG fingerprint if supplied.

Use the previous run's model configuration in .env (the supplied run used Google
gemini-3.5-flash-lite and OpenAI text-embedding-3-small; the fact judge was OpenAI
gpt-5.4-mini). Use --limit 1 with a unique output filename for an optional paid
smoke test, then run all questions without --limit. Full run is 20 question pairs
(40 independent answers, 20 shared plans). Use an existing ready Weaviate
instance if configured. No new dependencies.

## Read results

- index_audit: treatment size, setup embedding tokens, cache hit, changed URIs.
- summary.linking_changes: number of atomic issues with changed BM25/vector
  candidate membership or selected seed membership/order.
- summary.per_arm: candidate@5, shortlist, selected, and citation source-group
  recall, precision, MRR and coverage (on the common completed answerable pairs),
  direct seed-anchor recall@1/3/5/12 (union per question, not end-to-end recall),
  graph provenance, abstention accuracy, and strict fact judge accuracy.
- summary.strict_answer_outcomes_including_errors: both-correct, only-with,
  only-without, neither-correct. Strict judge correctness uses all attempted
  questions including failures; inspect judge_errors, completed_qa_pairs and
  both_judges_completed before drawing conclusions. Mean fact coverage uses
  successful judged answerable rows; its denominators can differ.
- summary.paired_deltas_with_minus_without: differences of the reported arm
  summaries, positive values favour enriched indexing. Source-group retrieval
  metrics use matched completed answerable pairs; strict accuracy uses all
  attempted questions. Provenance and mean fact coverage use available rows.
- pairs: both complete QA records, exact shared plan/vector hashes and actual
  seed/path diagnostics for each question. Results are checkpointed after each
  pair; status "complete" means all planned pairs attempted, not zero errors.

Compare the two arms within the same new JSON. Do not compare the no-alt arm
directly to an older run with different generated plans. Variability from
independent LLM generation/judging and the small benchmark limit generalization.
A zero difference is a valid result; do not treat this single study as evidence
that all semantic enrichment is unnecessary.
