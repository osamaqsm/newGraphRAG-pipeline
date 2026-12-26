# Verification record — v1.0

## Executed offline on the supplied pilot

Python 3.12.16; RDFLib 7.6.0; OpenAI SDK 2.54.0; Weaviate Python client 4.23.0; Pydantic 2.13.4.
The original combined and ABox TTL files are preserved byte-for-byte. The extracted ontology is the RDF triple-set difference (463 triples). The two input configurations were audited separately.

| Measure | Split TBox + ABox | Combined TTL |
| --- | ---: | ---: |
| RDF triples | 2338 | 2338 |
| Instance resource nodes (schema separated) | 378 | 378 |
| Instance resource-to-resource edges | 669 | 669 |
| Semantic concept search records | 203 | 203 |
| Semantic traversal edges | 99 | 99 |
| Source nodes (including containers/placeholders) | 172 | 172 |
| Source nodes with original text | 163 | 163 |
| Evidence text windows (observed tokenizer configuration) | 183 | 183 |
| Semantic concepts with direct source anchors | 203 | 203 |
| Source text nodes reachable in unbounded structural audit | 163 | 163 |
| Missing referenced standalone source texts | 3 | 3 |

The missing source nodes are article 43, article 56, and the referenced social-security law. These are warnings, not made-up evidence. Containers such as the entire law can validly lack standalone literal text. Unbounded structural reachability is **not** query-level recall or bounded retrieval accuracy.

## Tests

`python -m pytest -q`: **13 passed**. The tests cover RRF, exact window offsets, two variants of an unrelated synthetic ontology with different schema IRIs, structured profile request/response handling with a mock provider, semantic graph-only retrieval and exact RDF provenance, exception dependency traversal, missing reference detection, invalid citation and unsupported claim rejection, split and combined pilot consistency, cache identity, lack of old law URI assumptions, real pilot RDF retrieval (including a table row), API contract with a mock backend, and separation of text-only evaluation baselines. A dependency emitted a non-blocking pytest deprecation warning.

The automatic profiler was exercised with a deterministic mock LLM whose expected schema mappings are known. The real pilot audit uses an input-specific reviewed profile shipped as metadata. Pilot concept/evidence retrieval tests use deterministic token-hash vectors; they are logic tests, not model performance measurements.

The following commands also succeeded:
- `python -m scripts.prepare --profile data/pilot/profile.json --inspect-only`
- `python -m scripts.prepare --combined data/pilot/combined.ttl --profile data/pilot/profile_combined.json --inspect-only`
- CLI help for question and evaluation commands.

## Not verified in this environment

- Live Weaviate server, Docker deployment, provider model/embedding calls, LLM auto-profiling quality on unseen real legal ontologies, production retrieval or answer accuracy. Docker was unavailable and no user API credentials were used.
- The prior baseline was not run against this pilot; the previous graph schema assumptions differ. No comparable accuracy improvement is claimed. The evaluation runner and provisional questions are delivered for the next real run.
- Full-scale memory/latency, cross-domain independent legal evaluation, and complete OWL reasoning.
