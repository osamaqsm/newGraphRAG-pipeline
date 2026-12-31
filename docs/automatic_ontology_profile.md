# Automatic ontology profile and startup preparation

This is an initialization change, not a new retrieval, scoring, generation or judge methodology.

## Inputs

Configure two Turtle files in `.env`, for example:

```dotenv
ONTOLOGY_PATH=data/v6_3/ontology.ttl
ABOX_PATH=data/v6_3/abox.ttl
# KG_TTL_PATH=data/pilot/combined.ttl
# PROFILE_PATH=data/pilot/profile_combined.json
ARTIFACT_DIR=artifacts
AUTO_PREPARE=true
```

Use either split ontology/ABox or `KG_TTL_PATH` for a combined file. Combined input has precedence; comment out a stale combined path when using split input. Leave `PROFILE_PATH` commented for automatic mode. The existing LLM provider/model and credentials in the .env are used for profile generation. Embedding credentials and Weaviate (when selected) are still required. No model/provider is changed.

## Initialization lifecycle

1. Parse the TTL file(s), discover schema and instance vocabulary, and hash the exact input bytes. No legal names, predicate IRIs or expected article counts are assumed.
2. Load `artifacts/<fingerprint>/profile.json` if present and valid. Otherwise build it in batches using the existing ontology profiler. The profiler sees class/property labels, descriptions, hierarchy, domain/range, actual examples and observed literal/resource kinds. It returns typed role mappings and domain context.
3. Validate each batch for exact IRI membership and multiplicity, compatible roles and directions, scoped source classes and actual RDF literal/resource shapes. Only a failed structured-output/contract-validation batch is retried, with concise validation feedback. Default: one initial request plus at most two retries per batch (PROFILE_VALIDATION_RETRIES=2). Network/authentication/provider failures that are not validation errors propagate. Invalid mappings are not silently rewritten.
4. Validate the complete profile and build/validate GraphStore. An unusable graph cannot publish a newly generated profile; existing cached profile is not overwritten on failed regeneration. In automatic mode the profile is stored under its fingerprint, with graph validation diagnostics. Mapping validity is operational; it does not establish legal-semantic correctness.
5. Open or create the embedding cache and the concept index using the existing identity rules. Existing valid artifacts are reused; a missing index can be created from already cached vectors. Corrupt/mismatched existing files or incomplete Weaviate collections fail explicitly rather than being deleted or silently replaced.
6. Proceed with the unchanged question-answering pipeline. API startup and normal main.py startup share this initialization; the profiling LLM does not run per question. Changing the ontology or KG bytes selects a new artifact directory; it does not overwrite old datasets.

First-time preparation can make paid profile and embedding requests, take time and use substantial tokens for a large KG. A successful warm startup on the same frozen data/profile/index does not generate new profile or index embeddings. It still validates and loads the graph/index. Normal query-time calls remain.

## Usage

Start Weaviate when using it, then:

```bash
python -X utf8 main.py "Your question" --debug
```

To explicitly prepare without asking questions (still automatic profiling), or inspect before embedding:

```bash
python -X utf8 -m scripts.prepare --inspect-only
python -X utf8 -m scripts.prepare
```

For a deliberate fresh profile on the same input, remove/comment PROFILE_PATH and run `python -X utf8 -m scripts.prepare --force-profile`. Add `--inspect-only` to avoid indexing during inspection. A changed generated profile can require new embeddings; do not force it in the middle of an experiment. If a cached profile is invalid or an incomplete index exists, investigate the error before explicitly forcing or resetting. A stale explicitly configured profile fails its fingerprint check; it is not automatically ignored.

`PROFILE_PATH` is an optional frozen-profile override for controlled comparisons, not a required input. It is validated against the exact data and cannot overwrite the automatic profile file. Set `AUTO_PREPARE=false` to require already-prepared artifacts on normal startup (explicit scripts.prepare keeps its original function). Archived controlled-replay evaluators still require their existing artifacts and do not silently build them. No default change to graph traversal, concept linking, ranking, context budget, generator, judge, or benchmark.

## Tests

```bash
python -X utf8 -m pytest -q
```

The new offline tests use deterministic doubles to exercise cold startup, warm reuse, changed TTL identity, invalid-batch repair, bounded failure, explicit pinning and strict mode. They do not demonstrate live LLM mapping quality. A real run with the target ontology and provider is still required.
