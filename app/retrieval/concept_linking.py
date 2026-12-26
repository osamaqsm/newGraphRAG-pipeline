from app.indexing.search import ranks_fusion,rank_scores
def link_concepts(index,issue,vector,settings):
    dense=index.vector(vector,settings.vector_candidates)
    lexical=index.lexical(issue.lexical_query,settings.bm25_candidates)
    scores=ranks_fusion([dense,lexical],settings.rrf_k)
    ranked=rank_scores(scores,settings.graph_seeds_per_issue)
    maximum=max(scores.values(),default=1.)
    seeds=[(u,scores[u]/maximum) for u in ranked]
    return seeds,{"vector_candidates":dense,"bm25_candidates":lexical,"seed_scores":dict(seeds),"fused_scores":scores}
