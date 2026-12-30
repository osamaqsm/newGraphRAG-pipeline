# Evaluation-only patch: fact_spans_v3

No changes to app/, linking, retrieval, ranking, prompts used for generation,
KG, index/cache, settings, original benchmark or archived answers.

## Why the judge changed

- Each criterion has a complete/partial/absent verdict and exact numbered spans
  from the final answer; excerpts are reconstructed in code rather than copied
  by a language model. A criterion requires all material parts to be credited.
- Unknown/duplicate IDs, missing witnesses and contradictory verdicts are
  validation failures. One corrective judge-only retry is allowed. If still
  invalid the row is unresolved, not silently treated as a successful judge.
- Explicit numeric RHS guard still checks the value in the cited answer spans,
  with Arabic/Western digit normalization and without [citation] markers.
  The judge handles meaning, arithmetic, and units; the deterministic check is
  not a general mathematical prover and expects explicit numeric digits when
  the gold criterion has a numeric equation RHS.
- Correct abstention depends on answer content and sound evidence, not a
  pipeline status string. A truthful explanation citing related legal text is
  allowed if it does not guess the missing target and its claims are grounded.
- Content accuracy and grounded accuracy are separate; grounded accuracy also
  requires faithfulness to real verified cited windows (or a pure abstention).
- The judge remains probabilistic; human review of contested judgments is
  still useful. No scores from a live provider are implied by offline tests.

## Frozen scope review

The optional sidecar is SHA-256 bound to the 25-question benchmark, with the same
IDs, original question text, expected statuses, required sources, and references.
It narrows nine questions to their requested components; every other criterion
is retained. The original gold and scoped criteria are evaluated together in a
single structured judge call per answer (deduplicated); a validation failure may
cause one retry. The scope review is post-hoc: it was made after inspecting the
first run, is not an independently validated gold standard, and must be fixed
and reviewed before comparisons. Apply exactly the same benchmark, scope hash,
judge version and judge model to every method. Use the original-gold scores as
a parallel comparison; do not compare old v2 numbers directly to new v3 numbers.

## Rejudge the existing run without retrieval/generation

From the project root with the Python environment active:

    python -X utf8 -m pytest -q

    python -X utf8 -m evaluation.rejudge --benchmark data/benchmarks/v6_3_legal_benchmark_25.json --input results/v6_3_graph_only_25.json --output results/v6_3_graph_only_25_rejudged_v3.json --judge-provider openai --judge-model gpt-5.4-mini --scope-rubric data/evaluation_rubrics/v6_3_benchmark_25_scope_v1.json

Adjust the input path if your archived run has another name. Output must not
already exist. The original run and benchmark are not written. Old summary and
per-question judges are retained as previous_summary and previous_judge. Only
judge-model calls consume API tokens; no prepare, Weaviate, embeddings or
GraphRAG execution is required for rejudge.

For subsequent new runs, append the same --scope-rubric flag to evaluation.run.
Omit the flag to use only the original full gold. Semantic enrichment ablation
continues using the original full gold via the new judge.

## Main metrics (fractions, not percentages)

- judge_correct: all-attempted question-scoped answer accuracy, or original
  gold accuracy if no scope is provided.
- judge_gold_correct: all-attempted original required-fact accuracy.
- judge_grounded_correct: correct and faithful to cited evidence.
- judge_complete: all required scoped facts present, separate from factual
  errors; judge_gold_complete refers to full original gold.
- judge_answerable_accuracy / judge_unanswerable_abstention_accuracy:
  separate denominators, including failures.
- judge_mean_fact_coverage / judge_mean_gold_fact_coverage: mean over valid
  judged answerable rows with facts.
- judge_unresolved, judge_errors, judge_completed, judge_valid_accuracy:
  expose judge/API failures and conditional accuracy; failures count as
  non-passes in the all-attempted accuracy but do not assert the answer is wrong.
- judge_by_category: breakdown for direct, conditions, multi-source,
  calculations, tables, unanswerable, etc.
- status_based_abstention_accuracy: old pipeline-status-based measure retained
  for diagnosis, not the content-based negative-question accuracy.

Rejudge does not recompute retrieval recall, source precision, provenance,
latency or pipeline tokens. They remain exactly as recorded in the old run.
