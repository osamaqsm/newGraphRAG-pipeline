# Ontology-Adaptive Legal GraphRAG — v1.1

A standalone rebuild of the retrieval/generation layers of the previous Legal GraphRAG project. It consumes an RDF knowledge graph produced by the KG Builder, not a particular labor-law ontology. The original project remains the historical baseline.

**Production invariant:** semantic concept search → graph traversal → original source evidence → grounded answer. No global search over legal text is used in production. Legal scope, conditions, exceptions, definitions, consequences, and references are handled through operational roles mapped from the actual input. See [methodology and migration notes](docs/METHODOLOGY.md).

**Upgrading from v1.0 or running the historical 40-question evaluation?** See [v1.1 upgrade and original benchmark guide](docs/UPGRADE_v1.1.md). The same pilot can reuse its existing index.

## 1. Quick start (Windows, Git Bash)

Requires Python 3.11–3.12 (verified here with 3.12), Docker Desktop for the Weaviate backend, your own OpenAI API key for embeddings, and a supported LLM account or local Ollama instance.

Extract the ZIP and open the **LegalGraphRAG** folder in VS Code. Run:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

In Windows PowerShell instead:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`:
- Set `OPENAI_API_KEY` (used for embeddings regardless of generation provider).
- Set `PIPELINE_LLM_PROVIDER` and `PIPELINE_LLM_MODEL` to an available structured-output model. Default: OpenAI, `gpt-6-luna`. For consistency with your prior experiments, choose your existing model/provider instead.
- For Gemini, set `PIPELINE_LLM_PROVIDER=google`, the actual model ID in `PIPELINE_LLM_MODEL`, and `GOOGLE_API_KEY`. Other supported adapters: `anthropic`, `opencode`, `cohere`, `ollama`. Model endpoints and schema support depend on the selected provider/model.
- Replace `WEAVIATE_API_KEY` with your own long local key. The default connection is localhost:8080 and gRPC 50051. If occupied, adjust both corresponding `WEAVIATE_HOST_..._PORT` and `WEAVIATE_..._PORT` values. Do not reuse the old index as the new index schema is different.

For a fast credential-free graph audit and unit tests:

```bash
python -m scripts.prepare --profile data/pilot/profile.json --inspect-only
python -m pytest -q
```

The audit uses the reviewed profile shipped with the exact pilot data and writes a validation report. It does not call an API or require Weaviate. A new ontology without a precomputed profile needs an LLM during preparation.

Start Weaviate, then prepare the pilot:

```bash
docker compose up -d weaviate
python -m scripts.prepare --profile data/pilot/profile.json
```

This creates the graph-specific cached profile and embedding vectors, and a Weaviate collection containing the **semantic concepts only**. Preparation is repeatable and resumes from valid caches. To rebuild just this collection, add `--reset`. This does not delete other Weaviate collections or re-embed a valid cache.

Ask a question (UTF-8 terminal recommended):

```bash
python main.py "كيف تحسب مكافأة نهاية الخدمة للعامل غير الخاضع لقانون الضمان الاجتماعي؟" --debug --output results/answer.json
```

Or retrieval without answer generation (planner and evidence selection still use the LLM):

```bash
python -m scripts.ask "كيف تحسب مكافأة نهاية الخدمة للعامل غير الخاضع لقانون الضمان الاجتماعي؟" --retrieve-only --debug
```

For an HTTP API:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. Endpoints:
- GET `/health`
- POST `/ask`: `{"question":"...","include_debug":true}`
- POST `/retrieve`: same input, retrieval only.

The API contract is new; it is not a drop-in replacement for the old separate generation endpoint. The `scripts.ingest_kg` module remains an alias to the new preparation CLI.

### Without Docker

Set `INDEX_BACKEND=memory` in `.env` and run the same prepare and ask commands. The in-memory implementation uses actual embeddings, cosine search and BM25, and does not require a running database. It still requires real API credentials for normal online use. Unit tests use deterministic doubles and do not measure model accuracy. Weaviate and memory share the methodology but lexical tokenization/ranking may differ.

### Entire API in Docker (optional)

After filling .env:

```bash
docker compose up -d weaviate
docker compose run --rm api python -m scripts.prepare --profile data/pilot/profile.json
docker compose up -d api
```

The API is exposed locally at port 8000. If using a local Ollama model in Docker, configure `OLLAMA_BASE_URL` for a host reachable from the container. The image mounts `data` read-only and persists `artifacts` on the host.

## 2. Use any new KG Builder output

Two supported input shapes:
1. A combined Turtle file (TBox + ABox).
2. An ontology Turtle file and a separate instance Turtle file.

In `.env` set **one** shape. Example split input:

```dotenv
ONTOLOGY_PATH=data/new_domain/ontology.ttl
ABOX_PATH=data/new_domain/knowledge_graph.ttl
```

For combined input, instead set `KG_TTL_PATH=data/new_domain/combined.ttl` (takes precedence over split paths). Remove/unset `PROFILE_PATH` when switching to a new package. Automatic preparation is enabled by default. Start Weaviate if configured, then run:

```bash
python main.py "Your legal question" --debug
```

On first startup the pipeline creates a validated ontology profile, vector cache and concept index if missing. Later startups reuse those artifacts. `python -m scripts.prepare` remains available for explicit preparation, or set `AUTO_PREPARE=false` for strict reuse-only runs. See [automatic ontology profiling](docs/automatic_ontology_profile.md).

**No class/property hardcoding or source-code changes are needed.** The profile builder uses the actual RDF schema, descriptions, observed assertion shapes, and domains/ranges to create typed semantic/source/structural/legal mappings. It validates every returned IRI and caches the mapping. Inspect `artifacts/<fingerprint>/profile.json` and `validation.json`. A future integrated KG Builder can supply the same validated profile as an optional artifact. It is not required to rename resources to the pilot URI pattern.

For research, inspect the automatically generated profile and preserve it and its index identity for reproducible runs. To explicitly regenerate, run `python -m scripts.prepare --force-profile` (only when no supplied profile is configured). To reuse a reviewed mapping, set `PROFILE_PATH` to the corresponding JSON file. Profiles are tied to the exact input bytes; regenerate them for changed datasets. CLI path overrides apply only to the invocation; set .env so prepare and ask use the same inputs.

The combined pilot alternative is already shipped:

```bash
# First configure KG_TTL_PATH=data/pilot/combined.ttl in .env
python -m scripts.prepare --profile data/pilot/profile_combined.json --inspect-only
```

Remove an explicit PROFILE_PATH for the other input shape first. The supplied ontology is recovered from the difference between the exact combined and ABox inputs; combined and ABox are the original user files.

## 3. Evaluation

Run modes on the exact same corpus, questions, provider/model settings and embedding model. Each writes per-question results, literal evidence, retrieval/citation metrics, latency, reported token usage, and optionally LLM-judge results.

```bash
python -m evaluation.run --benchmark data/benchmarks/pilot_smoke_12.json --output results/legal.json --mode legal
python -m evaluation.run --benchmark data/benchmarks/pilot_smoke_12.json --output results/adaptive.json --mode adaptive
python -m evaluation.run --benchmark data/benchmarks/pilot_smoke_12.json --output results/semantic_text.json --mode semantic_text
python -m evaluation.run --benchmark data/benchmarks/pilot_smoke_12.json --output results/hybrid_text.json --mode hybrid_text
```

Optional `--judge-model MODEL_ID --judge-provider openai` (or another configured provider) and `--limit N`. The judge is an additional paid call per question. Token metrics reflect provider-reported usage when available, not actual billing. To compare the original historical system, run it separately on the same corpus/questions if its hardcoded schema supports that corpus; report incompatibilities as well as the results.

Modes:
- legal: full ontology-adaptive Legal GraphRAG.
- adaptive: same graph and concept search, no special legal dependency/context expansion and legal-specific planner/generator guidance reduced.
- semantic_text: evaluation-only dense source-text baseline.
- hybrid_text: evaluation-only dense + lexical source-text baseline.

The 12 Arabic prompts are **provisional smoke questions, not independent gold labels**. Before publishing accuracy, have legal experts review expected answers, applicable source groups (including valid alternatives), partial answer rules, negative cases, and annotations. The code does not assume a particular question count. The included pilot is not the full law.

## 4. Layout

```text
app/knowledge_graph/   RDF parsing, profile, graph store, validation, preparation
app/indexing/         descriptors, text windows, search, embedding cache, Weaviate
app/retrieval/        planner, RRF concept linking, traversal, dependencies, evidence
app/generation/       grounded structured claims and independent verification
app/llm/              shared provider adapters and OpenAI embeddings
app/pipeline.py       end-to-end orchestration
app/main.py           API
scripts/              prepare, ask, legacy ingestion alias
evaluation/           isolated text baselines and evaluation runner
data/pilot/           input TTLs and reviewed input-specific profiles
data/benchmarks/      provisional pilot benchmark
tests/                semantic adaptation, invariants, provenance, guardrails
docs/                 methodology, migration, verification
```

## 5. Operational limits

- Runtime auto-mapping is designed for new legal ontologies with sufficient schema semantics, citable original text and graph links. Opaque identifiers without descriptions/meaning, inadequate source links, or missing original text cannot reliably be repaired by retrieval, and are not fabricated. Inspect the profile and coverage diagnostics. The system performs selected RDFS/OWL hierarchy/subproperty/inverse navigation, not complete OWL reasoning.
- All claims must cite selected original evidence, pass a literal quotation check, and pass a semantic verifier. The latter is an LLM, not a proof of legal correctness. No external legal knowledge is injected. Missing qualifying information can cause partial answers or abstention. The structured output preserves limitations and retrieval warnings separately.
- The local adjacency and embedding cache are appropriate for the pilot and moderate graphs; capacity/latency must be assessed for larger corpora. Beam width, hops, candidate and token budgets are configurable, not tuned to fixed article counts.
- The package was tested offline with real RDF data and mocked model responses/embeddings. No provider calls or live Weaviate/Docker test were performed here. Neither accuracy improvement nor production deployment is claimed until the online benchmark runs. See [verification](docs/VERIFICATION.md).
- Source data and derived cache may be confidential. Online model/embedding providers receive descriptions, source text and question information as needed. Use only data you are authorized to send, and never share your .env.
