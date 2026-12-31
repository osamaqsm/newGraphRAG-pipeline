"""Bounded query-conditioned beam search on actual instance assertions."""
from collections import defaultdict
from app.knowledge_graph.models import Path,Step
from app.knowledge_graph.graph_builder import other
from app.indexing.search import cosine

def advance(path,edge,target,score,kind,relevance,dependency=False):
    direction="forward" if path.node_uri==edge.subject else "reverse"
    return Path(path.seed_uri,target,score,path.steps+(Step(edge.id,edge.subject,edge.predicate,edge.object,direction,kind,relevance),),
                path.visited+(target,),path.dependency or dependency)

def best_paths(paths,limit):
    by_key={}
    for p in paths:
        key=(p.seed_uri,p.node_uri,tuple(s.edge_id for s in p.steps))
        if key not in by_key or by_key[key].score<p.score:by_key[key]=p
    return sorted(by_key.values(),key=lambda p:(-p.score,p.node_uri,p.seed_uri,tuple(s.edge_id for s in p.steps)))[:limit]

def graph_search(store,vectors,query_vector,seeds,settings):
    beam=[Path(u,u,s,visited=(u,)) for u,s in seeds if u in store.descriptors]
    reached=list(beam); examined=0;truncated=False;similarities={}
    def relevance(e):
        if e.id not in similarities:similarities[e.id]=(1+cosine(query_vector,vectors["edge:"+e.id]))/2
        return similarities[e.id]
    for _ in range(settings.max_semantic_hops if settings.semantic_traversal_enabled else 0):
        next_paths=[]
        if hasattr(store,"prefetch"):
            store.prefetch(p.node_uri for p in beam)
        for path in beam:
            for e in store.semantic_edges[path.node_uri]:
                target=other(e,path.node_uri)
                if target in path.visited or target not in store.descriptors:continue
                if examined>=settings.max_edges_per_issue:
                    truncated=True;break
                examined+=1
                r=relevance(e)
                next_paths.append(advance(path,e,target,path.score*settings.path_decay*r,"semantic",r))
            if truncated:break
        if hasattr(store,"select_frontier"):
            beam=store.select_frontier(next_paths,settings.beam_width,seen_nodes={p.node_uri for p in reached})
        else:
            beam=best_paths(next_paths,settings.beam_width)
        reached.extend(beam)
        if not beam or truncated:break
    # Keep diverse best paths per reached concept for provenance.
    grouped=defaultdict(list)
    for path in reached:grouped[path.node_uri].append(path)
    retained=[p for paths in grouped.values() for p in best_paths(paths,settings.paths_per_evidence)]
    return retained,{"examined_semantic_edges":examined,"traversal_budget_exhausted":truncated,"reached_concepts":len(grouped)}
