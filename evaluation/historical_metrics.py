"""Article-level projections and historical rubric for frozen evaluation only.

These helpers never influence retrieval or generation. The benchmark adapter contains
the source-to-parent-article mapping derived from the original RDF's structural edges.
The old system had a separate routing gate; answer abstention is only a proxy for that
gate, so the adapted end-to-end measure must not be presented as identical routing accuracy.
"""
from typing import Literal
from app.knowledge_graph.models import StrictModel

class HistoricalJudge(StrictModel):
    correctness_grade: Literal[0,1,2]
    faithfulness_grade: Literal[0,1,2]
    missing_required_facts: list[str]
    unsupported_claims: list[str]
    reason_ar: str

HISTORICAL_RUBRIC = """You evaluate an Arabic legal question-answering system.

Use only:
1. the user question;
2. the required facts;
3. the retrieved legal evidence;
4. the generated answer.

Correctness:
2 = all required facts are correct and the answer fully answers the question.
1 = the answer is partially correct but misses or weakens an important part.
0 = the answer is substantially incorrect, misleading, or does not answer.

Faithfulness:
2 = every substantive legal claim is supported by the retrieved evidence.
1 = the main answer is supported, but there is a minor unsupported addition,
    overstatement, or imprecision.
0 = there is a major unsupported or contradictory legal claim.

Do not use external legal knowledge.
Do not penalize wording, style, or harmless paraphrasing differences.
Return the required strict JSON only."""

def project_sources(sources,source_map):
    # Unmapped sources must remain visible as non-gold data, not be silently dropped.
    return list(dict.fromkeys(source_map.get(uri,uri) for uri in sources))

def article_scores(required,acceptable,actual):
    ranked=list(dict.fromkeys(actual))[:5]
    req=set(required);rel=req|set(acceptable)
    return {"article_numbers_at_5":ranked,
            "hit_at_1":bool(ranked and ranked[0] in rel),
            "article_recall_at_5":len(req&set(ranked))/len(req) if req else None,
            "article_precision":len(rel&set(ranked))/len(ranked) if ranked and req else (0.0 if req else None)}

def historical_metrics(case,result,source_map,judge=None):
    r=result["retrieval"]
    candidate=project_sources([x["evidence"]["source_uri"] for x in r.get("candidate_pool",[])],source_map)
    selected=project_sources([x["evidence"]["source_uri"] for x in r["selected"]],source_map)
    cited=project_sources([x["source_uri"] for x in result["citations"]],source_map)
    required=case.get("required_articles",[]);acceptable=case.get("acceptable_articles",required)
    required_citations=set(case.get("required_citations",required))
    abstain=case.get("expected_behavior")=="abstain"
    abstained=result["status"]=="insufficient_evidence" and not result["claims"] and not cited
    selected_scores=article_scores(required,acceptable,selected)
    citation_recall=len(required_citations&set(cited))/len(required_citations) if required_citations else None
    citation_validity=len(set(cited)&set(selected))/len(cited) if cited else (1.0 if abstain else 0.)
    m={"candidate":article_scores(required,acceptable,candidate),"selected":selected_scores,
       "cited_articles":cited,"citation_recall":citation_recall,"citation_validity":citation_validity,
       "expected_behavior":case.get("expected_behavior","retrieve"),"answer_abstention_correct":abstained if abstain else not abstained,
       "correctness":None,"faithfulness":None,"end_to_end_pass_proxy":bool(abstained) if abstain else None,
       "judge":None}
    if judge and not abstain:
        payload={"question":case["question"],"required_facts":case.get("required_facts",[]),
                 "retrieved_legal_evidence":[{"article_number":source_map.get(x["evidence"]["source_uri"]),
                                              "text":x["evidence"]["text"]} for x in r["selected"]],
                 "generated_answer":result["answer"],"generated_citations":cited}
        j=judge.generate_structured(instructions=HISTORICAL_RUBRIC,payload=payload,response_model=HistoricalJudge,
                                    schema_name="simple_legal_generation_evaluation",max_output_tokens=1200)
        v=HistoricalJudge.model_validate(j.data)
        m.update(correctness=v.correctness_grade/2,faithfulness=v.faithfulness_grade/2,judge=v.model_dump(),
                 end_to_end_pass_proxy=bool(not abstained and selected_scores["article_recall_at_5"]==1
                     and v.correctness_grade==2 and v.faithfulness_grade>=1 and citation_validity==1 and citation_recall==1))
    return m

def summarize_historical(rows):
    """Use the same 36 answerable-case denominators, plus explicit execution errors."""
    from statistics import mean
    scored=[r["historical"] for r in rows if "historical" in r]
    eligible=[m for m in scored if m["expected_behavior"]!="abstain"]
    def avg(xs):
        vals=[x for x in xs if x is not None]
        return mean(vals) if vals else None
    s={"answerable_scored":len(eligible),"errors":len(rows)-len(scored)}
    for stage in ("candidate","selected"):
        for key in ("hit_at_1","article_recall_at_5","article_precision"):
            s[stage+"_"+key]=avg(m[stage][key] for m in eligible)
    for key in ("correctness","faithfulness","citation_validity","citation_recall"):
        s[key]=avg(m[key] for m in eligible)
    s["answer_abstention_accuracy"]=avg(m["answer_abstention_correct"] for m in scored)
    s["out_of_scope_answer_accuracy"]=avg(m["answer_abstention_correct"] for m in scored if m["expected_behavior"]=="abstain")
    # Do not advertise end-to-end rates when the historical judge was disabled.
    has_full_scoring=bool(eligible) and all(m["judge"] is not None for m in eligible)
    s["end_to_end_success_proxy"]=sum(bool(m["end_to_end_pass_proxy"]) for m in scored)/len(rows) if rows and has_full_scoring else None
    return s
