"""Only graph-reached original evidence may become a production candidate."""
from collections import defaultdict
import heapq,itertools
from app.knowledge_graph.models import Candidate
from app.retrieval.graph_traversal import advance,best_paths
from app.indexing.search import cosine

QUALIFYING_ROLES={"condition","exception","definition","applicability","temporal"}

def discover_evidence(store,vectors,query_vector,paths,issue_id,settings):
    heap=[];serial=itertools.count();candidates={};missing=set();processed=0;seen={}
    def local_similarity(uri):
        return max(((1+cosine(query_vector,vectors["evidence:"+i]))/2 for i in store.evidence_by_source[uri]),default=.5)
    def push(path,down,up,ref,can_descend):
        # Score text only for this already graph-reached source; never a global text search.
        score=(path.score if settings.evidence_ranking_mode=="graph_only"
               else path.score*(.5+.5*local_similarity(path.node_uri)))
        heapq.heappush(heap,(-score,next(serial),path,down,up,ref,can_descend))
    if hasattr(store,"prefetch"):
        store.prefetch(p.node_uri for p in paths)
    for p in paths:
        for uri,edge in store.anchors[p.node_uri]:
            if uri not in p.visited:
                role="reference" if "reference" in edge.roles and "evidence" not in edge.roles else "evidence_link"
                push(advance(p,edge,uri,p.score*settings.path_decay,role,1.),0,0,0,True)
    while heap and processed<settings.max_source_expansions:
        _,_,p,down,up,ref,can_descend=heapq.heappop(heap)
        uri=p.node_uri
        if uri not in store.sources:continue
        state=(uri,p.seed_uri,down,up,ref,can_descend,p.dependency)
        scores=seen.setdefault(state,[])
        if len(scores)>=settings.paths_per_evidence and p.score<=min(scores):continue
        scores.append(p.score);scores.sort(reverse=True);del scores[settings.paths_per_evidence:]
        processed+=1
        if hasattr(store,"prefetch_if_uncached"):
            store.prefetch_if_uncached(uri,[item[2].node_uri for item in heap[:31]])
        ids=store.evidence_by_source[uri]
        if not ids and not store.children[uri]:missing.add(uri)
        for eid in ids:
            ev=store.evidence[eid]
            c=candidates.setdefault(eid,Candidate(ev))
            c.paths=best_paths([*c.paths,p],settings.paths_per_evidence)
            c.issue_ids.add(issue_id);c.per_issue_scores[issue_id]=max(c.per_issue_scores.get(issue_id,0.),p.score)
            if settings.legal_mode:
                c.priority|=p.dependency
                c.legal_roles.update(ev.legal_roles)
                for step in p.steps:
                    e=store.edges[step.edge_id];c.legal_roles.update(e.legal_roles)
                c.legal_roles.update(store.nodes[p.seed_uri].legal_roles)
                for u in p.visited:
                    if u in store.nodes:c.legal_roles.update(store.nodes[u].legal_roles)
        # Directly reached containers can expand down. A parent reached from one leaf
        # must not enumerate every sibling article under the whole law.
        if down<settings.max_structural_depth and can_descend:
            for v,e in store.children[uri]:
                if v not in p.visited:
                    push(advance(p,e,v,p.score*settings.path_decay,"source_child",1.),down+1,up,ref,True)
        if up<settings.max_structural_depth:
            for v,e in store.parents[uri]:
                if v not in p.visited:
                    push(advance(p,e,v,p.score*settings.path_decay,"source_parent",1.),down,up+1,ref,False)
                    # Attach only qualifying siblings (e.g. notes) when the ontology provides that role.
                    if settings.legal_mode:
                        parent_path=advance(p,e,v,p.score*settings.path_decay,"source_parent",1.)
                        for sibling,se in store.children[v]:
                            if sibling in parent_path.visited:continue
                            if store.nodes[sibling].legal_roles&QUALIFYING_ROLES:
                                push(advance(parent_path,se,sibling,parent_path.score*settings.path_decay,"legal_context",1.,dependency=True),down,up+1,ref,False)
        if ref<settings.max_reference_depth:
            for v,e in store.references[uri]:
                if v not in p.visited:
                    push(advance(p,e,v,p.score*settings.path_decay,"source_reference",1.,dependency=settings.legal_mode),down,up,ref+1,True)
    return candidates,{"source_states_expanded":processed,"source_budget_exhausted":bool(heap),"missing_reference_sources":sorted(missing),"graph_reached_evidence":len(candidates)}
