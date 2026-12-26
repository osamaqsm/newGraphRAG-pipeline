"""Independently check reported paths and source spans against the loaded KG."""
def validate_paths(store,result,semantic_enabled=True):
    retrieval=result["retrieval"]
    seeds={u for issue in retrieval["diagnostics"]["issues"].values() for u in issue.get("seed_scores",{})}
    def valid_path(p,source):
        if p["seed_uri"] not in seeds or not p["steps"]:return False
        node=p["seed_uri"];visited=[node]
        for step in p["steps"]:
            edge=store.edges.get(step["edge_id"])
            if edge is None or (edge.subject,edge.predicate,edge.object)!=(step["subject"],step["predicate"],step["object"]):return False
            kind=step["kind"];direction=step["direction"]
            if not semantic_enabled and kind in ("semantic","legal_dependency"):return False
            if kind in ("semantic","legal_dependency"):
                if "semantic" not in edge.roles:return False
                if kind=="legal_dependency" and edge.dependency_direction not in (direction,"both"):return False
            elif kind in ("evidence_link","reference","source_reference","source_child","source_parent","legal_context"):
                required=({"evidence_link":{"evidence","reference"},"reference":{"reference"},
                           "source_reference":{"reference"},"source_child":{"structural"},
                           "source_parent":{"structural"},"legal_context":{"structural"}}[kind])
                if not edge.roles & required:return False
                follows=({"forward":"reverse","reverse":"forward"}.get(direction) if kind=="source_parent" else direction)
                if edge.direction not in (follows,"both"):return False
            else:return False
            if step["direction"]=="forward" and node==edge.subject:node=edge.object
            elif step["direction"]=="reverse" and node==edge.object:node=edge.subject
            else:return False
            visited.append(node)
        return node==source==p["node_uri"] and visited==p["visited"]
    def item_valid(e,paths):
        ev=store.evidence.get(e["id"])
        if not ev or not paths:return False
        return (ev.source_uri==e["source_uri"] and ev.text==e["text"] and
                (ev.start,ev.end,ev.source_text_index)==(e["start"],e["end"],e["source_text_index"]) and
                store.sources[ev.source_uri].texts[ev.source_text_index][ev.start:ev.end]==ev.text and
                all(valid_path(p,ev.source_uri) for p in paths))
    pool=retrieval.get("candidate_pool",[])
    selected=retrieval["selected"]
    sel={x["evidence"]["id"]:x for x in selected}
    pool_ids={x["evidence"]["id"] for x in pool}
    def citation_valid(c):
        x=sel.get(c["evidence_id"])
        if not x:return False
        e=x["evidence"]
        return ((c["source_uri"],c["start"],c["end"],c["source_text_index"])==
                (e["source_uri"],e["start"],e["end"],e["source_text_index"]) and
                bool(c["quotes"]) and all(q and q in e["text"] for q in c["quotes"]) and item_valid(e,c["paths"]))
    citations=result["citations"]
    return {"candidate_provenance_valid":all(item_valid(x["evidence"],x["paths"]) for x in pool) if pool else None,
            "selected_provenance_valid":all(x["evidence"]["id"] in pool_ids and item_valid(x["evidence"],x["paths"]) for x in selected) if selected else None,
            "graph_provenance_valid":all(citation_valid(c) for c in citations) if citations else None}
