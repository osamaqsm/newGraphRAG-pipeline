"""Coverage diagnostics; partial graphs are valid and missing evidence is explicit."""
from collections import Counter
def validate_graph(store):
    reachable=store.reachable_sources()
    text_sources={v for v,s in store.sources.items() if any(x.strip() for x in s.texts)}
    anchored={v for v in store.descriptors if store.anchors[v]}
    placeholders=sorted(v for v,s in store.sources.items() if v not in text_sources and not store.children[v])
    # No data-dependent fixed count/link name is checked.
    return {"triple_count":len(store.rdf),"instance_nodes":len(store.nodes),"instance_uri_edges":len(store.edges),
        "semantic_nodes":len(store.descriptors),"semantic_edges":sum("semantic" in e.roles for e in store.edges.values()),
        "sources":len(store.sources),"sources_with_text":len(text_sources),"evidence_units":len(store.evidence),
        "directly_anchored_concepts":len(anchored),"concepts_without_direct_anchor":sorted(set(store.descriptors)-anchored),
        "reachable_text_sources":len(reachable&text_sources),"unreachable_text_sources":sorted(text_sources-reachable),
        "reference_placeholders":placeholders,"role_counts":dict(Counter(r for n in store.nodes.values() for r in n.roles)),
        "warnings":store.warnings,"usable":bool(store.descriptors and store.evidence and reachable&text_sources)}
