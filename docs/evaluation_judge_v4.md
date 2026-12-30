# Legal Evaluation Judge V4 (atomic_consensus_v4)

## Scope
Evaluation only. No changes to app/, the KG, original benchmark, prompts used
by the answering pipeline, linking, traversal, ranking, embeddings or cache.

The benchmark-bound atomic rubric splits the 25 existing questions into 84
question-scoped criteria. It follows the earlier scope review with a few
clarifying splits; the 25 questions, original answer references and source
groups are untouched. This is a post-hoc review of question scope, not a new
independent benchmark. Freeze and review the sidecar before comparing methods.
The separate archived-review file contains provisional assistant judgments
of the archived answers, not expert-validated gold. It is used only after
scoring to identify disagreements, never supplied in the judge prompt.

## Simple final metrics
All rates are fractions: 0.8 = 80%.

- **Answer Accuracy:** fraction of all attempted questions that answer the
  requested criteria completely and correctly, or correctly abstain when the
  target is unavailable. Unresolved votes are uncredited, not declared false.
- **Correctness:** fraction of validly judged answers with at least one correct
  required atom and no material error, including correct abstentions. Omissions
  are measured separately. A bare refusal to an answerable question is not
  correct.
- **Completeness:** mean fraction of required atoms present across validly
  judged answerable questions. Unanswerable questions have no required atoms.
- **Faithfulness:** fraction of validly judged answers whose substantive claims
  are supported by verified cited evidence, question facts and valid arithmetic.
  A pure refusal without fabricated claims can be faithful. A correct but
  unsupported answer may have content accuracy but not faithfulness.
- **Abstention Accuracy:** fraction of all unanswerable questions correctly
  abstaining (grounded explanation allowed).
- Report judged/needs_review counts next to scores; conditional percentages
  must never be interpreted as all-attempted accuracy.

V4 replaces legacy duplicate judge metrics in its main summary (previous
summary and per-question judgments remain available in archives). The retrieval
metrics are unchanged. Per-atom details, exact answer spans and model votes
are included for audit, not additional headline metrics.

## How the evaluator works
One judge verdict per authored atomic criterion: present, missing, incorrect.
Witnesses use exact numbered answer spans; IDs and explicit numeric value
alternatives are verified in code. Numeric checks are necessary, not sufficient
for semantics; expected value alternatives are authored in the rubric, not
hardcoded to a law in runtime code. Equivalent number words depend on listed
alternatives for guarded numeric facts; unsupported alternatives can require review.

Two isolated calls score each answer against identical data. By default they
use the same configured judge model, not two different providers. An optional
--verify-model / --verify-provider selects a distinct model. A third call
occurs only when two valid reviews have not agreed on atom states and score
outcome. If no two valid votes agree, the row is unresolved and stays unscored.
Judge votes are probabilistic, can share mistakes, and require actual calibration
and review. This is not a mathematical proof of correctness. No answer is
changed and no retrieval is rerun when judging existing results.

## 1. Calibrate first
From the project root, with active venv:

    python -X utf8 -m pytest -q

    python -X utf8 -m evaluation.calibrate_judge_v4 --cases data/evaluation_rubrics/judge_v4_challenge_16.json --output results/judge_v4_calibration.json --judge-provider openai --judge-model gpt-5.4-mini

16 fictional legal-like labelled challenge cases are separate from the 25 labor
questions. Measure exact agreement, answer-accuracy agreement, precision,
recall, false positives and false negatives. Expected labels never enter model
prompts. The synthetic challenge is a diagnostic, not a substitute for independent
expert adjudication. Review all disagreements rather than interpreting a high
score on a small challenge set as universal reliability. Do not tune repeatedly
on these cases then call them an untouched test set.

## 2. After reviewing calibration, rejudge the archived run
    python -X utf8 -m evaluation.rejudge_v4 --benchmark data/benchmarks/v6_3_legal_benchmark_25.json --rubric data/evaluation_rubrics/v6_3_benchmark_25_atomic_v4.json --input results/v6_3_graph_only_25_rejudged_v3.json --output results/v6_3_graph_only_25_rejudged_v4.json --judge-provider openai --judge-model gpt-5.4-mini --reference-review data/evaluation_rubrics/v6_3_archived_review_v4.json

Optional reference review compares to the provisional assistant review only if
the exact archived answer hashes match; no labels are passed to either judge.
It does not override the automated judgment. A disagreement must be reviewed.
The reference review should be verified by a qualified reviewer before thesis
reporting. If interrupted, repeat the command with --resume (same inputs,
models and output). Every completed judgment is checkpointed. No retrieval,
generation, embedding or preparation calls occur. Use the same verifier config
for calibration, archived answers and future methods.

## 3. Future experiments
Use the existing evaluation.run command with the same benchmark and add
--atomic-rubric data/evaluation_rubrics/v6_3_benchmark_25_atomic_v4.json
instead of --scope-rubric, plus the same judge and optional verifier settings.
Only comparisons under the same frozen atomic rubric, judge version/model
and verification policy are directly comparable.

All automated unit tests here use mocks; running the actual judge requires
the user's API credentials. Nothing here claims live API accuracy.
