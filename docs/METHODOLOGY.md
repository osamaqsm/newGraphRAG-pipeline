# Methodology and migration from the historical GraphRAG

## Design goal and boundary

The KG Builder converts a legal ontology plus law text into RDF. This application consumes that output and uses it without assuming the legal domain, schema IRI, resource naming pattern, law length, or a fixed set of predicates. It is a generic **legal** retrieval architecture rather than a general-purpose multi-domain QA engine. Legal semantics are expressed as a small, stable internal interface: source/container/semantic entity, evidence, structure, reference, and qualifier roles such as right, obligation, condition, exception, definition, consequence, scope and temporal applicability. These are not required OWL class names. The mapping from input vocabulary to the interface is data, built once offline per input package or supplied as validated metadata.

## Offline preparation

1. Parse Turtle inputs with RDFLib; retain original triples and canonicalize blank nodes. Fingerprint input bytes. Discover named classes, properties, labels/comments, hierarchy, relation domains/ranges and actual instance usage.
2. Generate semantic and legal mappings in structured LLM batches from the observed schema. Validate IRI membership, no duplicate mappings, property shape, directions and evidence existence. Reuse reviewed profiles by fingerprint. Incomplete mapping can legitimately produce unknown roles or lower coverage; no invented fact.
3. Build typed graph objects with stable RDF identifiers, actual asserted instance-to-instance edges, semantic adjacency, dependency links, source anchors, source hierarchy and cross-references. Apply named-class superclass/equivalence and property hierarchy/inverse mappings; do not fabricate new edges.
4. Construct semantic concept descriptors from actual labels, descriptions, type labels, attributes and semantic neighborhood. Embed the concept descriptions; create edge descriptors from actual endpoints and predicate labels/comments, and evidence windows from original source text. Preserve evidence URI, original string, character offsets, source locator and source metadata. Split long texts into overlapping windows; no rewriting.
5. Store only concept search records in Weaviate (self-provided vectors and BM25 field). Keep RDF navigation and edge/evidence vectors locally. Cache vectors by exact dataset, profile, embedding model and representation fingerprint. Validate source reachability and exact index identity/membership.

## Online inference

1. **Legal query planning.** A structured prompt returns atomic issues, natural language semantic/lexical queries, facts and constraints, legal intent and required evidence. It receives the inferred domain context, not a fixed labor-law prompt. It does not answer or generate identifiers.
2. **Hybrid concept linking.** For each issue, retrieve up to 40 vector matches and 40 BM25 matches by default. Fuse rankings via reciprocal rank fusion:
   
   `RRF(v) = sum(1 / (k + rank_j(v)))`, where k=60 and missing hits contribute zero.
   
   Keep up to 12 seeds; normalize their fused scores by the best fused score. There is no external hints-to-URI matching.
3. **Query-aware graph search.** Beam search visits actual semantic instance edges in either direction, preserving direction in each step; prevent cycles. Relation relevance is derived from the question embedding q and edge embedding e, not hardcoded weights:
   
   `rel(q,e) = (1 + cosine(q,e))/2`
   `score(path + edge) = score(path) * decay * rel(q,e)`
   
   Default decay .85, max semantic hops 4, beam width 32. Keep the strongest paths per reached concept, with bounded edge-exploration budget.
4. **Legal dependency expansion.** Follow role-mapped qualifying dependency directions from high-ranked reached concepts, up to 2 extra levels. This preserves relevant qualifications even when their lexical or semantic similarity is low. Expansion scores decay, but do not depend on query-edge similarity. No creation of rules or conclusions based merely on labels.
5. **Evidence discovery.** Follow actual concept-to-source anchors and source references. For reached legal sources, navigate structural parents/children and, when legal mode is enabled, qualifying siblings. Parent traversal never fans out into all siblings of the law; reference/structure exploration is bounded. Each evidence candidate retains the graph path/seed and actual triples. Missing referenced text is flagged rather than inferred. Any local source-text scoring occurs only after reaching the source by graph traversal.
6. **Evidence ranking.** For each atomic issue use RRF of graph path score ranking + query/evidence cosine ranking + BM25 over reached evidence only. Merge across issues using round-robin, preserving one high-ranked candidate per issue and a legal dependency slot when present. Default shortlist 20 units and 12,000 token evidence context budget. The budget covers evidence payload serialization; not the whole model request. Actual context limits depend on chosen model.
7. **Sufficiency and generation.** LLM selects a minimal sufficient evidence set using valid shortlist IDs, per-issue support, conditions, exceptions, scope and definitions. A separate structured generation call creates individual claims with original quotations and citation IDs. The original RDF source text, not conceptual summaries, is authoritative.
8. **Verification and answer.** Deterministic checks reject invented IDs, quotes not contiguous in the selected originals (whitespace normalized), and citations outside selected issue evidence. A separate LLM verifier rejects unsupported or overbroad claims including overlooked qualifications. The result includes only accepted claims, references, graph path provenance, any limitations, and status answered/partial/insufficient_evidence. No outside-law answer fallback is allowed.

Defaults are tunable methodological hyperparameters, independent of law size or schema vocabulary. A small profile mapping enum and RDF/OWL standards are a stable technical contract, not hardcoded input terms. Arabic-aware Unicode normalization is retained as a language processing technique; no labor-law dictionary is imposed.

## Previous vs new implementation

Items below refer to the original uploaded project; the original is not modified.

| Previous code/design | New design | Outcome |
| --- | --- | --- |
| `rdf_loader.py`: fixed `LAW = Namespace("http://example.org/jordan-labor-law#")` | Actual RDF graph and full IRIs; schema discovery, profile | Removed namespace assumption |
| `ARTICLE_URI_PATTERN`: article number parsed from URI | Identifier property mapped from RDF literals; source hierarchy and exact URI | Removed URI-pattern parsing |
| Fixed node-kind checks such as `LAW.Article`, `LAW.Paragraph` | Class-to-role mapping and inherited types | Function retained, domain-specific implementation replaced |
| `SEMANTIC_ARTICLE_BRIDGES`: specific predicates including `supportedByArticle`, `regulatedBy`, `regulates` | Data-derived evidence mapping and direction | Fixed list removed, evidence traversal retained |
| `graph_retrieval.py`: `RELATION_WEIGHTS`, `TRAVERSABLE_RELATIONS`, exact Article URI checks | Actual semantic edges, query-conditioned relevance, beam and dependency exploration | Hardcoded predicates/weights removed |
| Fixed Article-only retrieval, ranking and evidence | Multigranular original source evidence, including nested/table sources when represented and connected | Generalized |
| Fixed size checks tied to one ontology/corpus | Actual counts, reachability, exact profile/index membership and diagnostic reports | Fixed counts removed |
| Labor-law-specific query and answer prompts | Ontology-domain context plus generic legal intent and sufficiency prompts | Replaced |
| Concept lexical/vector retrieval and graph-first methodology | Concept-only hybrid search with RRF, graph search then evidence ranking | Retained and redesigned |
| Existing provider selection and OpenAI embeddings | Provider adapter reused, isolated from methodology; credentials/config external | Retained |
| Article-based citations | Evidence window ID, original source URI, hierarchy, quote checks and graph provenance | Retained and generalized |

The new operational roles are the interface between the adaptive profiler and retrieval. The profile JSON files accompanying the pilot are reviewed, dataset-specific **metadata**, not fixed logic; an unrelated ontology can omit them and run automatic profiling. No pilot-specific IRI is referenced by production retrieval modules.

## Evaluation methodology

Keep the same exact corpus, embeddings, model and question set for legal, adaptive and text baseline modes. Compare retrieval source group recall, precision, MRR/coverage for candidate/selected/cited evidence; answer correctness, completeness and faithfulness after independent review; abstention, graph provenance validity, latency and reported tokens. Compare adaptive vs legal as an ablation for legal-specific understanding/expansion/verification. The old project is a separate baseline, with its schema compatibility limitation explicitly documented. No results from mocked responses are evidence of accuracy. Cross-ontology accuracy needs independently annotated real examples in multiple legal domains.

## Assumptions and integration contract

- Expected KG package: valid Turtle graph; sufficiently informative schema; original source text represented in the graph; semantic concepts linked to the relevant source units. Optional profile metadata follows `OntologyProfile` in `app/knowledge_graph/models.py`.
- No full OWL theorem prover, legal temporal engine, or numeric calculator is claimed. Relevant source metadata and legal qualifiers are carried into prompts when available; answers depend on the supplied evidence.
- The pipeline is currently two commands (offline prepare, then online ask/API). KG Builder can later call the preparation function/program on its outputs; the builder itself has not been modified or merged in this deliverable.
- The input package is fingerprinted by bytes for reproducibility. The current memory-resident graph and vector cache prioritize simplicity and transparent provenance; scale tests remain future work.
