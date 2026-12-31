"""Coverage-aware greedy packing on graph-reached candidates only."""
from collections import defaultdict, Counter
from app.retrieval.evidence_packing import packed_cost


def coverage_shortlist(candidates, settings, make_payload, issues=None):
    """Budgeted, deterministic, graph-only selection.

    Reserve strong evidence for each represented issue, then legal dependency
    evidence where reached. Allocate remaining capacity with diminishing returns
    on already supported issues, and prefer different source URIs/retained seeds.
    Path scores are normalized per issue so strong issues cannot overwhelm weak
    ones. No gold, legal-domain vocabulary, text scoring, or extra retrieval.
    Each retained candidate is original, with all original paths and text.
    """
    if settings.evidence_ranking_mode!="graph_only":
        raise ValueError("Coverage evidence policy requires graph_only ranking")
    # Materialize input order; candidate IDs are unique under rank_and_merge.
    candidates=list(candidates)
    maxima={}
    for c in candidates:
        for i,v in c.per_issue_scores.items():
            maxima[i]=max(maxima.get(i,0.),v)
    issue_order=list(issues) if issues is not None else list(maxima)
    quality={c.evidence.id:{i:(min(1.,max(0.,v/m)) if m>0 else 0.)
                            for i,m in maxima.items() if (v:=c.per_issue_scores.get(i)) is not None}
             for c in candidates}
    seeds={c.evidence.id:{p.seed_uri for p in c.paths} for c in candidates}
    selected=[];used=0;selected_ids=set();source_counts=Counter();seen_seeds=set()
    issue_quality=defaultdict(dict)
    rank={c.evidence.id:i for i,c in enumerate(candidates)}

    def take(c):
        nonlocal used
        if c.evidence.id in selected_ids or len(selected)>=settings.evidence_candidates:
            return False
        alias=f"E{len(selected)+1}"
        payload=make_payload(c,alias)
        tentative=[p for _,_,p in selected]+[payload]
        cost=packed_cost(tentative,settings)
        if cost>settings.evidence_context_budget:
            return False
        selected.append((alias,c,payload));used=cost
        selected_ids.add(c.evidence.id)
        uri=c.evidence.source_uri;source_counts[uri]+=1;seen_seeds.update(seeds[c.evidence.id])
        for i,q in quality[c.evidence.id].items():
            issue_quality[i][uri]=max(issue_quality[i].get(uri,0.),q)
        return True

    def reserve(i, legal=False):
        ordered=sorted((c for c in candidates if i in quality[c.evidence.id]
                        and (not legal or c.priority)),
                       key=lambda c:(-quality[c.evidence.id][i],rank[c.evidence.id]))
        if not ordered:
            return
        # Keep the policy's representative only if it is not already covered by
        # the best available candidate or a previously reserved legal dependency.
        if (ordered[0].evidence.id in selected_ids or
            (legal and any(c.evidence.id in selected_ids for c in ordered))):
            return
        for c in ordered:
            if c.evidence.id in selected_ids:return
            if take(c):return

    # Strong representative per atomic issue and one reached legal qualifier.
    for i in issue_order:reserve(i)
    if settings.legal_mode:
        for i in issue_order:reserve(i,legal=True)

    def gain(c):
        eid=c.evidence.id;uri=c.evidence.source_uri
        issue_gain=sum(q/(1.+sum(issue_quality[i].values())) for i,q in quality[eid].items())
        source_novelty=float(source_counts[uri]==0)
        seed_novelty=len(seeds[eid]-seen_seeds)/len(seeds[eid]) if seeds[eid] else 0.
        # Equal bounded diversity contributions; repeated windows stay eligible.
        return issue_gain*(1.+(source_novelty+seed_novelty)/2.)/(1.+source_counts[uri])

    while len(selected)<settings.evidence_candidates:
        remaining=sorted((c for c in candidates if c.evidence.id not in selected_ids),
                         key=lambda c:(-gain(c),rank[c.evidence.id]))
        if not remaining or not any(take(c) for c in remaining):
            break
    return selected,used
