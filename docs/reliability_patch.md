# LegalGraphRAG v1.1 — reliability and semantic traversal ablation

The patch targets v1.1 **after** apply_graph_only_ablation_v2.sh. It does not edit .env, the KG, ontology/profile, embeddings/index, benchmark, model defaults or prior result files. No prepare/reset is needed if existing artifacts match. All changes are ontology-agnostic.

## What changes

- Evidence selection canonicalizes its redundant global list from valid per-issue shortlist IDs. Invented evidence IDs and invalid issue IDs are still rejected.
- Original citations are recovered by exact substring matching or conservative layout normalization. A repaired quote is always an exact original source substring. No fuzzy lexical substitution or change to numerical values/negation is allowed; unsupported claims still fail the independent semantic auditor.
- The generator explicitly covers the original question and produces computed results in digits with units where required. A calculation marked complete must have an explicit result excerpt in an accepted claim, attested by the verifier. This is an LLM semantic/arithmetic check, not a formal calculator.
- Incomplete/rejected answers receive at most one additional generation and verification attempt using the *same* selected evidence. Previously accepted claims are retained. The new output is adopted only if verified completion improves; no-claim abstentions are not retried. Failed or non-improving repair retains the original. Disable optional repair with ANSWER_REPAIR_ENABLED=false in .env.
- The fact-based judge grades each required fact against literal spans from the final answer, not selected but uncited text. Faithfulness is assessed against actually cited legal windows and case facts. For gold facts containing an explicit numeric equation result after the last equals sign, the numerical output must be stated in digit form in the final answer and the witness (Arabic or Western digits accepted). This stricter reporting contract prevents formula-only false positives; answers with results only spelled out may receive a conservative miss. It does not prove all legal facts automatically. The historical article-level rubric is unchanged.
- The evaluation runner checks actual KG edge tuples, path continuity, role/direction, selected sources and original quotations. Empty citation lists yield null provenance rather than vacuous success. Completed retrieval remains saved if an optional judge fails.
- Existing legal (hybrid) and graph_only modes remain usable. graph_only_no_semantic explicitly disables semantic entity-to-entity traversal **and** semantic legal dependency expansion, keeping direct evidence, structural and reference traversal. Concept search, descriptor/index, and legal text reasoning stay unchanged. This isolates traversal, not all semantic information: concept descriptors still contain their original relational context.

## Run and compare

Assuming the existing pilot benchmark is kept at data/benchmarks/pilot_20_benchmark.json and the previous run at results/pilot_20_graph_only_run1.json (adjust paths if needed):

```bash
python -m pytest -q
python -m evaluation.run --benchmark data/benchmarks/pilot_20_benchmark.json --mode graph_only --paired-semantic-ablation --judge-provider openai --judge-model gpt-5.4-mini --output results/pilot_20_graph_only_run2.json
```

The optional paired flag performs **retrieval only** counterfactual with the exact same generated plan, query embeddings, seeds and budgets, without another LLM call. Compare summary.paired_semantic_ablation.with_semantic_shortlist_recall vs without_semantic_shortlist_recall and coverage. Additional/lost reached evidence counts measure candidate universe differences; under a fixed frontier budget, disabling edges may reach other sources. A small or zero difference is an empirical result, not proof that all future graphs are insensitive. The paired flag adds local graph computation and therefore latency includes it; do not directly compare latency to a nonpaired run.

For a separately generated full QA ablation (planner can vary):
```bash
python -m evaluation.run --benchmark data/benchmarks/pilot_20_benchmark.json --mode graph_only_no_semantic --judge-provider openai --judge-model gpt-5.4-mini --output results/pilot_20_no_semantic.json
```

Regrade the archived previous answers under the new fact rubric (judge calls only, no KG, embedding, retrieval or answer generation calls):
```bash
python -m evaluation.rejudge --benchmark data/benchmarks/pilot_20_benchmark.json --input results/pilot_20_graph_only_run1.json --output results/pilot_20_graph_only_run1_rejudged.json --judge-provider openai --judge-model gpt-5.4-mini
```

The archive and benchmark fingerprints must match. Rejudge never overwrites the archived file. Judge scores use all attempted questions as denominator, including execution and judge errors. Retrieval metrics use completed answerable questions. The new rubric is not directly comparable to the old judge's aggregate; compare rejudged run1 to run2. For a targeted run add --question-id P20-17 (repeat the flag for multiple IDs), with a distinct output path.

All tests use deterministic local or mocked LLM/embeddings; actual model accuracy and cost must be confirmed by running the frozen benchmark with your configured provider. Optional repair adds at most two model-stage calls for an incomplete answer, and rejudge incurs separate judge calls.
