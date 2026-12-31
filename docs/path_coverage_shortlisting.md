# Rank-preserving path-coverage shortlisting

This patch adds the optional `path_coverage` policy. It leaves Python and
SPARQL traversal, planner, linking, graph ranking, KG, ontology/profile,
cache/index, judge, generator, and defaults unchanged. It is restricted
to graph_only evidence ranking; all input candidates are already reached
by the graph. It performs no new similarity search, LLM calls or graph
queries.

## Motivation and exact methodology

The archived A/B/C retrieval pool had mean reached recall 96.74%, whereas
Compact shortlist recall was 91.01%. The earlier greedy coverage policy
was 89.20%; on some questions it exchanged relevant evidence for other
sources despite improving diversity. A graph-based surrogate is not
a guarantee of gold relevance. We therefore start from the feasible
Compact shortlist, preserve its original strong issue anchors, and
optimize the set conservatively (not rerank the complete pool from scratch).
The following objective and bounds are fixed heuristics defined before
running the new policy on the archived ranked pool; gold is never passed
to the policy. This is still development on an inspected benchmark,
not an independent held-out confirmation.

Let K be the existing evidence_candidates cap, B the existing
evidence_context_budget, and S a set of evidence units from the original
ranked pool. Aliases are assigned in original rank order. Define:

1. Rank fidelity R(S) = sum_{j in S} [1/log2(j+2)] / sum_{j=0..K-1}
   [1/log2(j+2)] (zero-based original rank, clip denominator to pool size).
   This rewards retention of high-ranked evidence and allows multiple
   distinct windows from one source.
2. Per-issue source support. q(j,i) is the saved graph score divided by
   its maximum over reached candidates for issue i. Keep the best q per
   (issue i, source URI u), denoted m(i,u,S). A(S) is the arithmetic mean
   over issues with positive support of
   log(1 + sum_u m(i,u,S)) / log(1 + sum of K highest pool source maxima
   for i). This gives diminishing returns within any issue and does not
   count duplicate source windows as independent source support.
3. Path coverage P(S) is the mean of available seed and branch coverage
   fractions. Normalize actual retained path scores by the greatest
   path score in the pool. Seed features use the seed URI. Branch
   features use (seed URI, directed edge ID) for the first edge and
   downstream semantic, legal-dependency and reference/context edges
   (the traversal's generic roles, not the ontology's predicate names).
   Divide a path's normalized score evenly among its distinct branch
   features, so longer paths do not automatically get higher mass.
   Each feature contributes its maximum retained weight; normalize
   each family by the sum of its maxima across the full ranked pool.
   Merged paths are not falsely assigned to individual issues.

U(S) = mean of the available normalized R, A, P families. There is no
trained weight, ground truth, text similarity or new expansion.

Algorithm:
- Compute exactly the old Compact shortlist and its actual packed cost.
- Protect the best saved graph-score candidate in that shortlist for
  every represented issue; in legal mode also protect the strongest
  existing reached dependency candidate for every represented issue
  where present. Resolve ties by original rank. This protects existing
  coverage anchors, not all baseline sources.
- Consider adding one unselected candidate (if room) or exchanging one
  unprotected selected candidate for one unselected reached candidate.
  Score moves by U; choose the highest-scoring feasible strict improvement
  among the top 2K proposed moves (stable rank-based ties). Calculate the
  **real packed JSON cost** plus the original margin before accepting.
- Repeat at most K times or stop when no checked move improves U. If
  nothing improves, return the original Compact shortlist exactly.
- Preserve original candidate objects, source URIs, text, offsets and
  paths; maintain original relative rank among selected items. Subsequent
  selection, generation, verification and repair use the existing
  lossless packing.

This is a bounded local search, not a globally optimal knapsack solver.
Increasing the surrogate objective cannot guarantee improved gold recall
or answer accuracy. The bounded exact-cost trials may miss feasible
moves; moving low-ranked relevant evidence can still reduce recall.
No evidence gets added from outside the graph-reached pool.

## Test first: zero-model-call retrieval comparison

Use the exact earlier frozen A/B/C traversal report AND its checksum-linked
.details.json. Same benchmark, profile, KG, index identity and budgets.
No Weaviate, embedding, SPARQL or model calls; no rebuild.

```bash
python -X utf8 -m evaluation.compare_evidence \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --replay results/v6_3_traversal_comparison.json \
  --include-path-coverage \
  --output results/v6_3_path_coverage_comparison.json
```

The report compares legacy, compact, coverage and path_coverage with
the original scoring functions. Report contains shortlist recall,
precision, coverage, candidate_at_5, missing required source groups and
the paired recall win/loss counts against Compact. Per-question
changes_vs_compact records added and removed source/evidence IDs,
protected anchor retention, and surrogate scores. Full evidence paths
are retained in the details sidecar. Use a fresh output name.
Check unchanged Compact metrics against the earlier controlled report:
shortlist recall 91.01%, 7 missing source groups on the full 25.
Do not interpret a higher surrogate objective as higher accuracy.

## Only after the offline comparison: optional controlled answer replay

Use the new flags in the existing paired evaluation (defaults unchanged).

```bash
python -X utf8 -m evaluation.compare_end_to_end \
  --benchmark data/benchmarks/v6_3_legal_benchmark_25.json \
  --replay results/v6_3_traversal_comparison.json \
  --reference-rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json \
  --pipeline-provider google --pipeline-model gemini-3.5-flash-lite \
  --judge-provider openai --judge-model gpt-6-luna \
  --baseline-policy compact --challenger-policy path_coverage \
  --output results/v6_3_controlled_compact_vs_path_coverage.json
```

That run makes real LLM calls and is NOT necessary for the first
comparison. Reported latency excludes the archived graph discovery.

For normal production use select `--mode graph_only --traversal sparql
--evidence-policy path_coverage` on evaluation.run or
`--evidence-ranking graph_only --traversal sparql --evidence-policy path_coverage`
on scripts.ask/main.py. The previous policies remain available.
