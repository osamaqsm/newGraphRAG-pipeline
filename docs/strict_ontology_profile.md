# Strict automatic ontology profiling

This patch strengthens only ontology profile preparation and validation; it does not change RDF, retrieval, SPARQL/Python traversal, evidence ranking, answer generation, the judge, or benchmark settings.

## Method

1. Load RDF and discover the exact class and property inventories. Use named class inheritance and actual assertions. No application vocabulary, namespace, identifier pattern or fixed dataset count is assumed.
2. Ask the model for operational/legal class semantics in class-only batches. Freeze those class mappings for the property stage. Reject incompatible inherited source/concept roles rather than guessing.
3. Compute a complete property census: actual literal/resource value kinds and the classified roles of the actual endpoints. Standard RDF/SKOS labels, standard descriptions of semantic entities, typed non-text semantic values and unused properties are handled programmatically. Unused exact OWL inverses/equivalents may inherit an observed mapping.
4. Only request remaining property meanings from the model, with the frozen role assignments, observed endpoints and allowed operational roles. Custom text aliases/descriptions versus facts, evidence versus reference, and parent/child meaning require semantic interpretation. Incorrect IRI sets, incompatible roles or value kinds trigger bounded validation retries on that batch. A property abstention on observed resource relations is explicit rather than silently using the generic semantic fallback.
5. Determine cross-layer evidence/reference navigation from actual semantic/source endpoints. For source-to-source navigation, semantic meaning is still required. A declared dependency with an unambiguous qualifying endpoint on every observed semantic pair can use the operational rule-to-qualifier convention; ambiguous directions are not guessed. No RDF triples or inferred legal rules are written.
6. Build the graph using existing GraphStore and verify that every classified evidence link connecting the semantic and source layers is admitted as an actual anchor. Report anchors and unanchored cross-layer links by predicate. A failed projection cannot publish an automatic profile. This validates operational consistency, not legal completeness or factual truth.

## Inspect without spending embedding tokens

Use split ontology/ABox inputs (or the combined TTL) in your existing .env, and COMMENT OUT any PROFILE_PATH override. From the project root in Git Bash:

```bash
python -X utf8 -m pytest -q
ARTIFACT_DIR=artifacts_strict_profile_test python -X utf8 -m scripts.prepare --inspect-only
```

Use a separate artifact directory to preserve the existing prepared experimental baseline. This first inspection uses your configured profile LLM but creates no embeddings. Review:
- `artifacts_strict_profile_test/<fingerprint>/profile.json`
- `artifacts_strict_profile_test/<fingerprint>/profile_audit.json` — automatically handled properties, model-delegated properties, model call counts, deterministic corrections, and projection.
- `artifacts_strict_profile_test/<fingerprint>/validation.json` — structural and coverage diagnostics. The new `profile_operational` section includes eligible/admitted/blocked evidence-link counts and per-property information.

A nonzero unanchored cross-layer count or missing concept coverage is a diagnostic to review, not automatically proof of bad RDF: cross-layer links can serve purposes other than evidence. Zero blocked edges means that classified evidence anchors were preserved, not that all necessary legal facts were classified correctly. An ambiguous or inaccurate LLM semantic classification is still possible.

To deliberately rebuild a profile in the same isolated directory, add `--force-profile`. If validation fails, the previous successful cached profile is retained; the validation error is surfaced. Only after inspection is accepted, run preparation without `--inspect-only` (using the same artifact directory) to build an index. The new profile may require new embeddings.

The default automatic path checks the cache against the strict contract. An explicitly supplied `PROFILE_PATH` or previously prepared read-only workflow with `AUTO_PREPARE=false` remains available for a controlled historical comparison; those historical inputs do not have to satisfy the new profiling policy. No legacy cache is modified merely by installing the patch.
