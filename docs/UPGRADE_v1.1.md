# v1.1 — Question-relative answer completeness and historical evaluation

## Upgrade without rebuilding the pilot

1. Back up the working v1.0 folder. Extract the v1.1 ZIP and copy the contents of its LegalGraphRAG directory over the existing LegalGraphRAG directory, allowing source-file replacement. The ZIP contains no .env, local virtual environment, vector cache, runtime results or API keys. Keep your existing .env, .venv, artifacts, and results.
2. Existing pilot profile and vector identity are unchanged when RDF, profile, tokenizer and search/representation settings are unchanged. There is no need to re-index the same pilot purely for the status fix. If you moved files instead of merging, restore the existing profile cache under the previous artifacts path or prepare again.
3. Retain the working provider/model settings. The shipped default has been updated from the discontinued gpt-5-nano to gpt-6-luna. For research comparisons select the historical provider/model if still available; do not silently change models.

From the existing environment:

```bash
python -m pytest -q
python main.py "كيف تحسب مكافأة نهاية الخدمة للعامل غير الخاضع لقانون الضمان الاجتماعي؟" --debug --output results/pilot_v1_1_answer.json
```

Compare with data/runs/pilot_v1.0_answer.json, the preserved real result supplied by the researcher. The offline replay confirms that a correctly classified informational request with the same verified claims can return answered/informational despite a nonblocking scope caveat. The new model's actual live classification and answer still need a real run.

## What changed

- Planned atomic issues now contain question_type: informational (general rule or calculation method), applicability (case-specific legal determination), or calculation (specific numerical output). These are independent of ontology and legal domain. The original question, not a keyword list or a law-specific rule, determines the type.
- Evidence selection and answer generation distinguish missing **required** facts/evidence from optional case information.
- The existing claim verifier now also produces a structured assessment for each atomic issue, using the original user request, accepted claims and selected evidence. It considers earlier observations, but consolidates and reclassifies them instead of concatenating every warning from three LLM stages.
- Output retains status/applicability/limitations and adds caveats and issue_assessments. Limitations now mean blockers to completion. Caveats are nonblocking. Search warnings remain separate. Complete answers need a complete assessment and verified claim coverage for every requested issue, with no rejected claims; case-specific applicability must be determined; missing facts or a missing requested numerical result still block completion. No added LLM call. Calculation validation is semantic model-based, not a deterministic legal calculator.
- Claim-level quote validation remains unchanged. The new final assessment must not conceal unsupported or rejected claims.
- Added an optional, class-scoped source_text role to profile metadata for ontologies that reuse a property for source text and descriptive annotations. The original graph's rdfs:comment contains both legal source texts and general summaries. Its reviewed profile scopes citable texts to the actual article/paragraph/definition classes. This metadata is not law-specific runtime code; old profiles with no scope retain the same index identity.
- Vector/BM25 counts, RRF, graph hop/beam/expansion budgets, evidence shortlist size and token budget were not changed. The legal query prompts were updated, so the model's generated queries and retrieval results can vary even though the retrieval algorithms/settings were not changed.

## Run the original historical 40-question evaluation

The exact original RDF file is now included in data/original/jordan_labor_law_full_knowledge_graph.ttl (4,758 triples). The exact frozen 40-question file is included in data/benchmarks/jordan_labor_law_fresh_final_40_v3_1.json; its SHA-256 matches the supplied historical Gemini runs. The original corpus was copied byte-for-byte from the uploaded historical repository. Original 40 questions, gold facts, acceptable/required articles, citation requirements and expected behavior are unchanged. The old benchmark itself did not record a corpus hash, so it establishes the intended corpus, not independent proof of bytes used by every old run.

For the first live comparison use the provider/model and judge from the historical model evaluations, if both are accessible in your own accounts. The Gemini historical record uses:
- PIPELINE_LLM_PROVIDER=google
- PIPELINE_LLM_MODEL=gemini-3.5-flash-lite
- GOOGLE_API_KEY=(your existing key)
- OPENAI_EMBEDDING_MODEL=text-embedding-3-small
- judge provider openai, judge model gpt-5.4-mini (historical ID; verify availability).

Set in .env:

```dotenv
KG_TTL_PATH=data/original/jordan_labor_law_full_knowledge_graph.ttl
PROFILE_PATH=data/original/profile_reviewed.json
```

Combined input takes precedence over split pilot paths. The shipped original profile was reviewed against real schema and actual assertions, not generated by a live LLM. It enables a deterministic reproducible corpus preparation and protects non-verbatim summary comments. To test automatic schema adaptation independently, remove PROFILE_PATH and use --force-profile, then inspect the inferred mapping and constraints before the benchmark; do not mix a reviewed vs auto-generated profile across repeated runs without recording that choice.

Start Weaviate if it is not already running. Create the original corpus-specific index, without deleting the pilot:

```bash
python -m scripts.prepare --inspect-only
python -m scripts.prepare
```

The first command audits RDF only. The second prepares vectors and the separate original corpus index; it calls the embedding API if not cached.

Smoke-check before a full paid run (optional):
```bash
python -m evaluation.run --benchmark data/benchmarks/original_40_adapted.json --output results/original_smoke_2.json --mode legal --limit 2
```

Run the full frozen benchmark with the historical model and judge if available:

```bash
python -m evaluation.run --benchmark data/benchmarks/original_40_adapted.json --output results/original_40_run1.json --mode legal --judge-provider openai --judge-model gpt-5.4-mini
```

Repeat with distinct output filenames for run2/run3 if comparing the historical three-run mean and sample standard deviation. These runs incur model/embedding API usage. If the historical model or judge is retired/inaccessible, use a common currently available model for both pipelines and re-evaluate the historical answers with the same judge, or label the results as a cross-model comparison. Do not treat a different judge or model as a pure methodology comparison.

The adapted benchmark preserves all old fields and adds source groups, ancestor article projection and KG fingerprint. Only question text enters production inference. The runner refuses a mismatched KG. Evaluation separately reports article-level candidate (pre evidence selection) and selected (post selection) Hit@1, Recall@5, Precision (required and acceptable articles), citation recall/validity, answer abstention, and old 0/1/2 correctness and faithfulness rubric when judge is set. It counts unique parent articles, not article + paragraph as separate articles. Historical summary JSONs are included under data/original/historical_evaluations.

**Metric caveat:** Old retrieval had independent route/abstain, article reranking and full-article context. The new system evaluates final abstention and may select individual paragraphs/windows; therefore the historical-style end_to_end_success_proxy and out-of-scope answer accuracy are deliberately labeled as proxies, not exact recreations of old routing metrics. Compare stage-aligned measures and disclose the changed evidence granularity. Scores with failed requests or no judge should not be treated as verified full-benchmark accuracy. The 40 questions are a previously used regression set, not an unseen holdout.

## Verified offline

- 26 tests passed, including original data validation, original benchmark field preservation and article projection, informational/applicability/calculation/mixed tests, regression replay of the user's actual v1.0 result (with mocked revised judge), quote checks and old index identity check with a fixed tokenizer.
- Original graph audit: 4,758 triples; 736 ABox resource nodes; 212 searchable concepts; 524 source/container nodes, 523 with original source text, 523/523 reachable in unbounded audit; no missing source placeholders. With UTF-8 byte fallback, 649 evidence windows. Window count depends on tokenizer configuration. These are structural metrics, not question-level answering accuracy.
- The exact pilot input and historical corpus remain unchanged. No credentials or live API calls were used during this revision. No new accuracy/latency result on the 40 questions is claimed.
