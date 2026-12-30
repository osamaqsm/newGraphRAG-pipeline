# Reference-grounded legal evaluation (v1.2)

This is an evaluation-only replacement methodology. V4 or earlier judges remain
for reproducibility; select the new one explicitly. No GraphRAG, KG, indexing,
retrieval, ranking, generation or dataset changes.

## Two independent judgments
1. **Content:** question, final answer, frozen question-scoped criteria, reference
   answer, independent PDF article passages/table rows, expected answerability.
   No retrieved evidence.
2. **Grounding:** question, final answer, cited evidence windows only (quotes
   checked against selected windows). No gold, expected answerability or
   content verdict.

Exactly two single-attempt OpenAI structured requests per completed answer.
The production provider has retry policies; the new evaluation-only adapter
uses zero SDK retries and never retries list/schema errors or incomplete responses.
No consensus, tie breaker, difficulty weighting, or extra requests. Invalid
witness IDs, model uncertainty or conflicting verdicts become needs_review
with the reason recorded, not invented scores. Model judgments remain fallible;
IDs and full, exact candidate sentence quotations are checked mechanically, but
entailment is assessed by the judge. The v1.1 revision uses separate unavailable-
target content schema (refusal, guess, mixed, no_response) without required-fact
output, and one grounding verdict per candidate sentence (including headings and
refusals). This is one grounding request, not one request per sentence. The
aggregate faithfulness logic and content scores are unchanged. Candidate spans
retain exact offsets and preserve decimal numbers and trailing citation markers.
Raw returned responses and token usage are preserved even if validation fails or
output is incomplete; API failures with no response are recorded as errors.
The v1 development run found 6/10 exact agreements, 3 unresolved cases, and one
incorrect pass involving paid versus unpaid leave. The new implementation
rejects substituted answer quotes, but exact quotation alone does not guarantee
correct interpretation of a genuine quote. Re-run the development set, using the
same model, before testing the untouched held-out split. The v1.1 development run had 7/10 exact agreements, 1 unresolved case, and two
grounding false negatives on a shared logical inference. The v1.2 revision explicitly
permits source-grounded logical entailment, including application of a rule and its
exceptions to question facts, while forbidding unstated premises and inference from
silence alone. Its unavailable-target schema separates the classification reason
from the review_reason field. A valid negative decision is not uncertainty.
Nonempty review_reason still routes to needs_review unchanged; no automatic
overrides or rescoring of saved model outputs. Version identifiers distinguish
v1, v1.1 and v1.2; use new output filenames. No test-set tuning.


## Metrics
For an answerable question, each required criterion is present, missing or
incorrect. Correctness = at least one criterion present and no material
incorrect criterion/additional proven error. Completeness = present / required.
Answer accuracy = correctness AND completeness=1. An unrelated answer,
empty response or bare refusal does not pass. Faithfulness = all substantive
claims entailed by actually cited verified evidence or supported arithmetic;
a pure refusal is N/A. A correct but uncited answer can pass answer accuracy
while failing faithfulness. An unanswerable question uses explicit abstention
without guessing the missing target or asserting a proven falsehood;
correctness and completeness N/A; abstention accuracy and answer accuracy
both equal this abstention decision. Contextual explanation is evaluated
separately for faithfulness. Unresolved rows are not awarded a pass; answer
accuracy and abstention accuracy use all applicable attempted questions,
other means use applicable judged rows. Denominators and review counts are
always reported alongside scores. Do not compare old and new judge scores
without rescoring both archived answer sets using the same frozen new rubric.

## Data and calibration
- v6_3_reference_rubric_25.json: uses original 25 question IDs and scope review
  (post-hoc, no alteration of original benchmark), reference answers and
  relevant full articles extracted from the supplied 55-page PDF (mechanical
  whitespace/glyph normalization, possible adjacent headings); four table
  rows/notes manually transcribed with explicit locators and page numbers.
  The source SHA-256 is recorded; the entries rely on the supplied legal
  corpus, not current-law research. Missing external instrument cases use the
  relevant referral provisions, not fabricated external law.
- v6_3_judge_calibration_30.json: all 15 unused questions from the original 40,
  two controlled answer variants each. Development: 5 questions / 10
  answers. Held-out: 10 questions / 20 answers. No question overlap with the
  main 25, although all use the same law and may share source articles.
  Expected labels are provisional assistant-authored; manually verify/freeze
  them before model selection. Synthetic PDF-based citations do not measure
  retrieval. Do not tune on the held-out split. No live API trial of v1.2 has been run here.

## Commands (run from project root)
Review the JSON first, install patch; run pytest:
```bash
python -X utf8 -m pytest -q
python -X utf8 -m evaluation.calibrate_reference_judge --cases data/evaluation_rubrics/v6_3_judge_calibration_30.json --split dev --output results/reference_dev_v12.json --judge-provider openai --judge-model gpt-5.4-mini
```
Use a model available to your API account; the name is a configurable example.
After choosing and freezing the judge on development, evaluate the held-out split:
```bash
python -X utf8 -m evaluation.calibrate_reference_judge --cases data/evaluation_rubrics/v6_3_judge_calibration_30.json --split test --output results/reference_test_v12.json --judge-provider openai --judge-model gpt-5.4-mini
```
Read agreements and inspect disagreements before trusting benchmark scores.
Rejudge archived answers (replace paths with actual original files):
```bash
python -X utf8 -m evaluation.rejudge_reference --benchmark data/benchmarks/v6_3_legal_benchmark_25.json --rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json --input results/ORIGINAL.json --output results/reference_rejudged_v12.json --judge-provider openai --judge-model gpt-5.4-mini
```
Use --resume only for interrupted rejudging with exactly the same input and
model; previous results are preserved. For future pipelines, add
`--reference-rubric data/evaluation_rubrics/v6_3_reference_rubric_25.json`
to evaluation.run with the frozen benchmark, same judge model and appropriate
retrieval mode, not --atomic-rubric or --scope-rubric.
