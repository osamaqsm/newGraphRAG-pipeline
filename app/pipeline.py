"""Complete inference orchestration, independent of legal vocabulary and model provider."""
from dataclasses import asdict
import time
from app.retrieval.query_planner import plan_question
from app.retrieval.concept_linking import link_concepts
from app.retrieval.graph_traversal import graph_search
from app.retrieval.sparql_traversal import SparqlTraversalView
from app.retrieval.dependency_expansion import expand_dependencies
from app.retrieval.evidence_retrieval import discover_evidence
from app.retrieval.evidence_ranking import rank_and_merge,shortlist,select_evidence
from app.retrieval.source_ranking import reorder_candidates,ordering_metadata
from app.generation.answer_generator import generate_draft
from app.generation.citation_verifier import verify_claims
from app.generation.answer_repair import repair_if_needed
from app.generation.answer_status import IssueAssessment,finalize_status
from app.indexing.vector_store import OpenAIEmbedder
from app.knowledge_graph.preparation import prepare_graph,open_index

class TrackedLLM:
    def __init__(self,llm):self.llm=llm;self.calls=[]
    def generate_structured(self,**kwargs):
        t=time.perf_counter();r=self.llm.generate_structured(**kwargs)
        usage=getattr(r,"usage",None)
        self.calls.append({"stage":kwargs["schema_name"],"latency_seconds":round(time.perf_counter()-t,4),
            "input_tokens":getattr(usage,"input_tokens",0),"output_tokens":getattr(usage,"output_tokens",0)})
        return r

def serialize(obj):
    if isinstance(obj,(set,frozenset)):return sorted(obj)
    if isinstance(obj,dict):return {k:serialize(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [serialize(v) for v in obj]
    return obj

def candidate_debug(c):
    return serialize({"evidence":asdict(c.evidence),"paths":[asdict(p) for p in c.paths],"score":c.score,
            "issue_ids":sorted(c.issue_ids),"graph_scores":c.per_issue_scores,"legal_dependency":c.priority,"legal_roles":c.legal_roles})

class LegalGraphRAG:
    def __init__(self,settings,store,index,vectors,embedder,llm):
        self.settings=settings;self.store=store;self.index=index;self.vectors=vectors;self.embedder=embedder;self.llm=llm
    @classmethod
    def from_settings(cls,settings):
        from app.llm.llm_provider import build_pipeline_llm
        store,report,root=prepare_graph(settings,allow_profile_build=settings.auto_prepare)
        if not report["usable"]:raise RuntimeError("KG lacks graph-reachable legal evidence; inspect validation report.")
        embedder=OpenAIEmbedder(settings)
        try:
            index,vectors,_=open_index(settings,store,root,embedder,prepare=settings.auto_prepare)
            try:return cls(settings,store,index,vectors,embedder,build_pipeline_llm(settings))
            except Exception:index.close();raise
        except Exception:embedder.close();raise
    def close(self):
        self.index.close()
        if hasattr(self.embedder,"close"):self.embedder.close()
        if hasattr(self.llm,"close"):self.llm.close()
    def _retrieve(self,question,llm):
        if len(question.strip())<3:raise ValueError("Question is too short")
        plan=plan_question(question,self.store.profile,llm,self.settings)
        issues={f"I{i}":v for i,v in enumerate(plan.atomic_issues,1)}
        texts=["\n".join([v.issue,v.semantic_query,*v.provided_facts,*v.constraints]) for v in issues.values()]
        vecs=self.embedder.embed(texts)
        if len(vecs)!=len(issues):raise ValueError("Query embedding count mismatch")
        query_vectors=dict(zip(issues,vecs))
        per_issue={};debug={};counterfactual={};paired=None
        traversal_store=(SparqlTraversalView(self.store) if self.settings.traversal_backend=="sparql" else self.store)
        disabled=(self.settings.model_copy(update={"semantic_traversal_enabled":False,"paired_semantic_ablation":False})
                  if self.settings.paired_semantic_ablation else None)
        for i,issue in issues.items():
            v=query_vectors[i]
            seeds,link_debug=link_concepts(self.index,issue,v,self.settings)
            before_sparql=traversal_store.diagnostics() if isinstance(traversal_store,SparqlTraversalView) else None
            paths,graph_debug=graph_search(traversal_store,self.vectors,v,seeds,self.settings)
            dependencies,dep_debug=expand_dependencies(traversal_store,paths,self.settings)
            candidates,source_debug=discover_evidence(traversal_store,self.vectors,v,[*paths,*dependencies],i,self.settings)
            per_issue[i]=candidates
            debug[i]={**link_debug,**graph_debug,**dep_debug,**source_debug}
            if before_sparql is not None:
                debug[i].update({k:val-before_sparql[k] for k,val in traversal_store.diagnostics().items()})
            if disabled is not None:
                # Same actual plan, query vector and selected seeds; no new LLM or index calls.
                direct_paths,_=graph_search(traversal_store,self.vectors,v,seeds,disabled)
                direct_dependencies,_=expand_dependencies(traversal_store,direct_paths,disabled)
                counterfactual[i],_=discover_evidence(traversal_store,self.vectors,v,[*direct_paths,*direct_dependencies],i,disabled)
        ranked=rank_and_merge(per_issue,issues,query_vectors,self.vectors,self.settings)
        ranked=reorder_candidates(ranked,issues,self.settings)
        limited,used=shortlist(ranked,self.settings,issues)
        if disabled is not None:
            direct_ranked=rank_and_merge(counterfactual,issues,query_vectors,self.vectors,disabled)
            direct_ranked=reorder_candidates(direct_ranked,issues,disabled)
            direct_limited,_=shortlist(direct_ranked,disabled,issues)
            paired={"same_plan_and_seeds":True,
                    "with_semantic":{"ranked_evidence_ids":[c.evidence.id for c in ranked],
                                     "shortlist_source_uris":[c.evidence.source_uri for _,c,_ in limited]},
                    "without_semantic":{"ranked_evidence_ids":[c.evidence.id for c in direct_ranked],
                                        "shortlist_source_uris":[c.evidence.source_uri for _,c,_ in direct_limited]}}
        selection=select_evidence(question,issues,limited,llm,self.settings)
        return plan,issues,ranked,limited,selection,debug,used,paired

    def retrieve(self,question,include_debug=True):
        llm=TrackedLLM(self.llm);t=time.perf_counter()
        plan,issues,ranked,limited,selection,debug,used,paired=self._retrieve(question,llm)
        return self._retrieval_result(question,plan,ranked,limited,selection,debug,used,llm,t,include_debug,paired)

    def _retrieval_result(self,question,plan,ranked,limited,selection,debug,used,llm,t,include_debug,paired):
        allowed=set(selection.selected_evidence_ids)
        out={"question":question,"evidence_ranking_mode":self.settings.evidence_ranking_mode,"plan":plan.model_dump(),"selection":selection.model_dump(),
             "ranked_candidate_count":len(ranked),"shortlist_tokens":used,
             "selected":[{"alias":alias,**candidate_debug(c)} for alias,c,_ in limited if alias in allowed],
             "diagnostics":{"issues":debug,"llm_calls":list(llm.calls),"embedding_input_tokens":self.embedder.request_tokens.get() if hasattr(self.embedder,"request_tokens") else None,"latency_seconds":round(time.perf_counter()-t,4)}}
        out["semantic_traversal_enabled"]=self.settings.semantic_traversal_enabled
        out["traversal_backend"]=self.settings.traversal_backend
        out["evidence_policy"]=self.settings.evidence_policy
        out["evidence_ordering"]=ordering_metadata(self.settings.evidence_ordering)
        out["source_text_similarity_used"]=(self.settings.evidence_ranking_mode=="hybrid" or self.settings.evidence_ordering=="source_hybrid")
        if self.settings.traversal_backend=="sparql":
            out["traversal_method"]=SparqlTraversalView.version
        if paired is not None:out["diagnostics"]["paired_semantic_ablation"]=paired
        if include_debug:out["candidate_pool"]=[{"alias":alias,**candidate_debug(c)} for alias,c,_ in limited]
        return out

    def ask(self,question,include_debug=False):
        # A caller never supplies evidence text directly to generation. Retrieval happens here.
        llm=TrackedLLM(self.llm);t=time.perf_counter()
        plan,issues,ranked,limited,selection,debug,used,paired=self._retrieve(question,llm)
        allowed=set(selection.selected_evidence_ids)
        selected=[p for alias,_,p in limited if alias in allowed]
        arabic=plan.language.lower().startswith("ar") or any("\u0600"<=ch<="\u06ff" for ch in question)
        no_evidence="لم تتوفر أدلة قانونية كافية في المعرفة المسترجعة للإجابة بشكل موثوق." if arabic else "The retrieved knowledge does not contain sufficient legal evidence for a reliable answer."
        retrieval_warnings=[]
        if any(d["missing_reference_sources"] for d in debug.values()):
            retrieval_warnings.append("تشير بعض المسارات إلى مصادر لا يتوفر نصها في قاعدة المعرفة." if arabic else "Some graph paths reference sources whose text is unavailable.")
        if any(d["traversal_budget_exhausted"] or d["dependency_budget_exhausted"] or d["source_budget_exhausted"] for d in debug.values()):
            retrieval_warnings.append("توقّف بعض الاستكشاف عند ميزانية البحث المحددة." if arabic else "Some graph exploration reached its configured budget.")
        rejected=[];accepted=[];assessments=[];citations=[]
        repair_info={"attempted":False,"adopted":False}
        if selected:
            draft=generate_draft(question,plan,selected,selection,llm,self.settings)
            accepted,rejected,assessments=verify_claims(question,issues,draft,selected,selection,llm,self.settings)
            accepted,rejected,assessments,repair_info=repair_if_needed(
                question,plan,issues,draft,selected,selection,llm,self.settings,arabic,
                accepted,rejected,assessments)
        by_alias={alias:c for alias,c,_ in limited}
        citation_number={};answer_parts=[];claims=[]
        for claim in accepted:
            refs=[]
            for quote in claim.supporting_quotes:
                alias=quote.evidence_id;c=by_alias[alias];ev=c.evidence
                if alias not in citation_number:
                    citation_number[alias]=len(citations)+1
                    citations.append({"citation":citation_number[alias],"evidence_id":ev.id,"source_uri":ev.source_uri,
                                      "locator":ev.locator,"source_text_index":ev.source_text_index,"start":ev.start,"end":ev.end,
                                      "quotes":[],"paths":[asdict(p) for p in c.paths]})
                ci=citations[citation_number[alias]-1]
                if quote.quote not in ci["quotes"]:ci["quotes"].append(quote.quote)
                refs.append(ci["citation"])
            answer_parts.append(claim.text.rstrip()+" "+"".join(f"[{r}]" for r in dict.fromkeys(refs)))
            claims.append({"claim_id":claim.claim_id,"issue_id":claim.issue_id,"text":claim.text,"citations":list(dict.fromkeys(refs))})
        if not accepted and not assessments:
            # No final audit was possible: preserve issue-specific known evidence gaps.
            assessments=[IssueAssessment(issue_id=i.issue_id,completion="unsupported",
                           applicability="undetermined",missing=i.missing,caveats=[]) for i in selection.issues]
        status,applicability,limitations,caveats,issue_assessments=finalize_status(issues,accepted,rejected,assessments,arabic)
        out={"status":status,"question":question,"answer":"\n".join(answer_parts) if claims else no_evidence,
            "applicability":applicability,"retrieval_warnings":retrieval_warnings,"limitations":limitations,
            "caveats":caveats,"issue_assessments":issue_assessments,"claims":claims,
            "citations":serialize(citations),"rejected_claims":rejected,"answer_repair":repair_info,
            "retrieval":self._retrieval_result(question,plan,ranked,limited,selection,debug,used,llm,t,include_debug,paired)}
        return out
