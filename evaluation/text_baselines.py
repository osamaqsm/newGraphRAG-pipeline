"""Evaluation-only global text retrieval; never imported by production pipeline."""
from app.pipeline import LegalGraphRAG
from app.retrieval.query_planner import plan_question
from app.knowledge_graph.models import Candidate
from app.retrieval.evidence_ranking import shortlist,select_evidence
from app.indexing.search import cosine,bm25_scores,rank_scores,ranks_fusion

class TextBaseline(LegalGraphRAG):
    mode="hybrid_text"
    def _retrieve(self,question,llm):
        plan=plan_question(question,self.store.profile,llm,self.settings)
        issues={f"I{i}":v for i,v in enumerate(plan.atomic_issues,1)}
        vecs=self.embedder.embed([v.semantic_query for v in issues.values()])
        docs={i:e.context+"\n"+e.text for i,e in self.store.evidence.items()}
        merged={};rankings=[];debug={}
        for (issue_id,issue),v in zip(issues.items(),vecs,strict=True):
            dense=rank_scores({i:cosine(v,self.vectors["evidence:"+i]) for i in docs},self.settings.vector_candidates)
            lex=rank_scores(bm25_scores(issue.lexical_query,docs),self.settings.bm25_candidates)
            scores=ranks_fusion([dense]+([lex] if self.mode=="hybrid_text" else []),self.settings.rrf_k)
            ranks=rank_scores(scores);rankings.append(ranks)
            for i in ranks:
                c=merged.setdefault(i,Candidate(self.store.evidence[i]));c.issue_ids.add(issue_id);c.score=max(c.score,scores[i])
            debug[issue_id]={"baseline":self.mode,"graph_reached_evidence":0,"retrieved_text_candidates":len(ranks),
                "missing_reference_sources":[],"traversal_budget_exhausted":False,"dependency_budget_exhausted":False,"source_budget_exhausted":False}
        ordered=[]
        for i in range(max(map(len,rankings),default=0)):
            for rank in rankings:
                if i<len(rank) and rank[i] not in ordered:ordered.append(rank[i])
        ranked=[merged[i] for i in ordered];limited,used=shortlist(ranked,self.settings)
        selection=select_evidence(question,issues,limited,llm,self.settings)
        return plan,issues,ranked,limited,selection,debug,used,None
