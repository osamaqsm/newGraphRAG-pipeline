"""Legal qualification expansion independent of similarity-only pruning."""
from collections import defaultdict
from app.retrieval.graph_traversal import advance,best_paths
from app.knowledge_graph.graph_builder import other

def expand_dependencies(store,paths,settings):
    if not settings.semantic_traversal_enabled or not settings.legal_mode or not settings.dependency_depth:return [],{"dependency_paths":0,"dependency_budget_exhausted":False}
    # Prioritize discovered rules/entitlements and other high-scoring concepts; don't
    # force expansion of every low-quality hit. Direction is inferred offline in the profile.
    frontier=(store.select_frontier(paths,settings.beam_width) if hasattr(store,"select_frontier")
              else best_paths(paths,settings.beam_width));results=[];seen=set();budget=settings.max_dependency_nodes
    exhausted=False
    for _ in range(settings.dependency_depth):
        next_paths=[]
        if hasattr(store,"prefetch"):
            store.prefetch(p.node_uri for p in frontier)
        for p in frontier:
            for e in store.dependencies[p.node_uri]:
                v=other(e,p.node_uri)
                if v in p.visited or v not in store.descriptors:continue
                pair=(p.node_uri,e.id,v)
                if pair in seen:continue
                if len(seen)>=budget:exhausted=True;break
                seen.add(pair)
                # A legal qualifier is useful even if the lexical/dense similarity to the question is low.
                next_paths.append(advance(p,e,v,p.score*settings.path_decay,"legal_dependency",1.,dependency=True))
            if exhausted:break
        frontier=(store.select_frontier(next_paths,settings.max_dependency_nodes,seen_nodes={p.node_uri for p in results})
                  if hasattr(store,"select_frontier") else best_paths(next_paths,settings.max_dependency_nodes))
        results.extend(frontier)
        if not frontier or exhausted:break
    return results,{"dependency_paths":len(results),"dependency_budget_exhausted":exhausted}
