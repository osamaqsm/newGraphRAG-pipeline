# Simple legal LLM-as-a-judge (v1)

This evaluation-only revision deliberately returns to the original pipeline's
one-call holistic legal generation judge. It keeps the historical 0/1/2
correctness and faithfulness grades, with additions for the current question-
scoped ground truth and unavailable external-document cases. It is an adapted
prompt, not a byte-identical replay of the historical evaluation.

## Input / output

One full generated answer, question, required facts, independent reference
answer/passages and verified cited windows are sent in one structured OpenAI
request. No sentence splitting, answer witnesses, span IDs, question_only
flags, cross-judge consistency checks, retries, or consensus. Gold is explicitly
for content; faithfulness is assessed solely using cited evidence and question
facts. Because both are in one model call, source contamination is a possible
limitation; inspect the decisions and compare on the frozen calibration cases.

The JSON has six fields:
- correctness_grade: 0 wrong, 1 partial without material error, 2 complete and correct;
  null for an unavailable target.
- faithfulness_grade: 0 major unsupported/error, 1 minor unsupported, 2 all supported,
  null for no substantive assertions.
- missing_required_facts: list of IDs of missing/partial criteria.
- incorrect_required_facts: list of IDs of contradicted criteria.
- correct_abstention: true/false for unanswerable targets, null otherwise.
- reason_ar: concise explanation.

The two short fact lists use only criterion IDs already in the frozen benchmark,
not new extraction or answer-witness identifiers. Python validates only the
structured contract and those lists. Technical errors stay needs_review; no
retry or auto-overriding. Raw model verdict, response text and usage are retained.
API provider and strict one-request behavior are unchanged.

## Strict metrics (comparison with reference-grounded v1.2)

For answerable rows, correctness = positive grade and at least one correctly
covered fact, with no incorrect required fact. A material additional error
should receive grade 0. Completeness = correctly covered criteria / required
criteria; missing and incorrect lists are disjoint. Faithfulness = grade 2
(all substantive claims supported), grade 0/1 fails strict faithfulness, and
null is non-applicable. Answer accuracy requires correctness, all criteria
covered, and the model's full grade 2 (conservative safeguard against an
inconsistent partial grade). This is the same full-answer target as before;
raw ordinal grades remain separately visible. For unanswerable cases,
correctness/completeness N/A; answer accuracy and abstention accuracy use the
explicit abstention decision. Aggregation/denominators are unchanged. Old
historical ordinal grade means and strict current benchmark metrics are not
interchangeable. Do not mix judge versions across compared runs.

## Calibration

The same original frozen 30 answers, 15 question IDs, labels and split names
are retained byte for byte. Both splits have already been used or inspected
during the previous judge development/assessment: this rerun is a controlled
diagnostic comparison, NOT a newly independent held-out validation. The expected
labels are provisional and need human legal review. No live API run of this
new revision was conducted during implementation; unit tests use mock verdicts.

Install the patch after reference-grounded v1.2 and test:
```bash
python -X utf8 -m pytest -q
python -X utf8 -m evaluation.calibrate_reference_judge --cases data/evaluation_rubrics/v6_3_judge_calibration_30.json --split all --output results/simple_judge_calibration.json --judge-provider openai --judge-model gpt-5.4-mini
```
This uses 30 requests, one per answer, without GraphRAG; the JSON includes
aggregate and per-split results. The existing --split dev and --split test are
also accepted separately. Preserve the previous JSON files.

Rejudge archived results only after deciding to use this version:
```bash
python -X utf8 -m evaluation.rejudge_reference --benchmark data/benchmarks/v6_3_legal_benchmark_25.json --rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json --input results/ORIGINAL.json --output results/simple_judge_rejudged.json --judge-provider openai --judge-model gpt-5.4-mini
```
Substitute actual file paths. Future evaluation.run calls can select the same
--reference-rubric and judge model. The KG, index, pipeline, prompts for answer
generation, benchmark and archived results are not changed by this patch.
