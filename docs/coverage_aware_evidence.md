# Graph-grounded coverage-aware evidence selection

## Scope

The preceding controlled retrieval experiment found identical Python and
SPARQL reachability/ranking with fixed seeds, and a reached recall of 96.74%
vs shortlist recall of 85.43%. This patch improves the evidence-selection
input, not graph discovery. No ontology, KG, profile, index, cached vector,
query planner, traversal, gold benchmark or judge changes. Previous modes
and metrics are preserved. Default evidence policy remains **legacy**.

## Three policies

- `legacy`: unchanged rank_and_merge and shortlist plus per-item metadata.
- `compact`: the same original ranked order; lossless request-local
  metadata sharing. Each identical (full source-qualified key, ordered
  distinct values) pair occurring in multiple evidence units is stored
  once in source_metadata_dictionary. Candidate references point to that
  entry; unique entries remain inline. If packing is not smaller, retain
  the original representation. Rebuild the dictionary independently for
  the selected subset at generation, verification and repair: no dangling
  references. The original evidence text, source URI, locator, all
  metadata values, graph path, offsets and citation identity are preserved.
  The actual packed evidence JSON fragment (plus an eight-token margin per
  candidate) is measured by the same configured tokenizer to enforce the
  existing evidence context budget. This is an evidence-fragment budget,
  not a claim about total API tokens. LLMs are told how to interpret refs
  and that metadata is identification/context, not standalone legal proof.
- `coverage`: compact packing plus graph-grounded deterministic shortlist.
  Restricted to graph_only mode; no evidence text BM25, embeddings, LLM
  calls or additional graph discovery. Reserve a highest-scoring
  representative per atomic issue, then one reached dependency per issue
  in legal mode when capacity allows. Fill remaining slots by a marginal
  score. For raw graph score s(c,i), normalize q(c,i)=s(c,i)/max s(*,i).
  Accumulated support U_i is the sum of best selected q per distinct source
  for issue i. The gain is:
  sum_i q(c,i)/(1+U_i) * (1+(new_source+new_seed_fraction)/2)/(1+source_count).
  Source novelty is exact URI novelty; seed novelty uses actual retained
  paths, not KG-specific labels. Tie-break by original ranking. Multiple
  windows of the same source remain eligible; no unsupported claim of
  semantic completeness or hard source deduplication. All selections must
  fit the same max evidence count and packed token budget.

The weight and diversity formula is a heuristic chosen before evaluating
the new policy: do not tune it using gold labels inside retrieval.
The current rank_and_merge output and semantic path ranking stay unchanged;
coverage changes order at shortlist selection. The full raw evidence
remains available for provenance independent of compact model payloads.

## Offline comparison with the previous frozen SPARQL pool

Keep both previous results/v6_3_traversal_comparison.json and its
.details.json sidecar together (the compact report checksum is checked).
Use the same existing benchmark and prepared graph/profile.

```bash
python -X utf8 -m evaluation.compare_evidence \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --replay results/v6_3_traversal_comparison.json \
  --output results/v6_3_evidence_comparison.json
```

Zero LLM, embedding, Weaviate and SPARQL calls: this reconstructs actual
archived adaptive SPARQL candidates from local prepared KG text windows
using the ranked trace, scores and path steps. Checksums of replay sidecar,
frozen inputs, ranking trace, KG fingerprint, index/window/tokenizer
identity and settings must match. Every path revalidates and the legacy
shortlist IDs and token cost must reproduce exactly. Each method uses the
same ranked pool and budgets; only packing/shortlist policy differ.
Gold source groups are used only after selection for evaluation. Report
records reached recall, shortlist recall/precision/MRR/coverage, hit at
five distinct shortlisted sources (candidate_at_5), missing groups,
candidate counts, token costs and selection latency. No generation/judge
metrics are claimed. If any paired case fails, the report records errors
and comparative means only over complete matched cases, terminating with
a non-zero exit code. Full shortlist paths and exact packed evidence
fragments are in the new audit sidecar. Prior traversal sidecar retains
the entire pool.

## Production use (after comparison)

```bash
python -X utf8 -m evaluation.run \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --mode graph_only --traversal sparql --evidence-policy coverage \
  --reference-rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json \
  --judge-provider openai --judge-model gpt-6-luna \
  --output results/v6_3_graph_only_25_coverage_luna.json
```

Use --evidence-policy compact to isolate compression or legacy to restore
the previous shortlist behavior. The active .env is not edited; the
environment may set EVIDENCE_POLICY explicitly. No preparation or index
rebuild is necessary. New evaluation metadata records evidence_policy.
The previous traversal comparison forces legacy policy to retain its
meaning, even if .env changes.
