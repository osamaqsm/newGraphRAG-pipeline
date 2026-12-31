"""Frozen Compact shortlist budget/cap sensitivity and source-rank diagnostics.

No embeddings, planner, index, LLM, or SPARQL calls. Only budget and count
settings change after validating the archived graph-reached pool.
"""
import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from app.config import Settings
from app.indexing.vector_store import index_identity
from app.knowledge_graph.preparation import prepare_graph
from app.retrieval.evidence_ranking import shortlist, evidence_payload
from app.retrieval.evidence_packing import packed_cost, pack_evidence
from evaluation.compare_evidence import load_comparison, rebuild_candidates
from evaluation.compare_traversal import CONFIG_KEYS, sha
from evaluation.result_format import (details_path, digest, display_numbers,
                                      mean, now, write_json)
from evaluation.run import score_sources

SCHEMA = "legal-graphrag-evidence-budget-sensitivity.v1"
SCORES = ("recall","precision","mrr","coverage")
STAGES = ("candidate_at_5","shortlist")


def arm_name(budget, cap):
    return f"b{budget}_k{cap}"


def design(base_budget, base_cap, budgets=None, caps=None):
    """Fully crossed grid, always including the archived baseline."""
    budgets = sorted({base_budget, *(budgets or [math.ceil(base_budget*4/3), math.ceil(base_budget*5/3)])})
    caps = sorted({base_cap, *(caps or [math.ceil(base_cap*1.5)])})
    if min(budgets)<1000 or min(caps)<1:
        raise ValueError("Budget must be >=1000, cap must be positive")
    if len(budgets)*len(caps)>20:
        raise ValueError("Limit comparison to at most 20 configurations")
    return budgets,caps


def config(settings,budget,cap):
    return settings.model_copy(update={"evidence_policy":"compact",
        "evidence_context_budget":budget,"evidence_candidates":cap})


def hits(groups,source_uris):
    actual=set(source_uris)
    return {i for i,g in enumerate(groups,1) if actual.intersection(g)}


def group_diagnostics(groups,candidates,limited,cap):
    """Diagnose actual decisions of the existing ordered Compact loop.

    When cap is hit, candidates following the last accepted rank were never
    visited; otherwise all candidates were examined. A candidate examined
    but not accepted was skipped by the real packed token-budget check.
    No counterfactual minimum-cost claim is made from this classification.
    """
    ranks={c.evidence.id:i for i,c in enumerate(candidates,1)}
    if len(ranks)!=len(candidates):
        raise ValueError("Duplicate candidate identity")
    selected={c.evidence.id for _,c,_ in limited}
    selected_ranks=[ranks[c.evidence.id] for _,c,_ in limited]
    if len(selected_ranks)!=len(selected) or selected_ranks!=sorted(selected_ranks):
        raise ValueError("Compact shortlist is not a unique in-order subsequence")
    cap_hit=len(limited)==cap
    scanned=selected_ranks[-1] if cap_hit else len(candidates)
    reached=hits(groups,[c.evidence.source_uri for c in candidates])
    covered=hits(groups,[c.evidence.source_uri for _,c,_ in limited])
    source_rank={u:i for i,u in enumerate(dict.fromkeys(c.evidence.source_uri for c in candidates),1)}
    rows=[]
    for i,g in enumerate(groups,1):
        matching=[c for c in candidates if c.evidence.source_uri in g]
        mr=[ranks[c.evidence.id] for c in matching]
        token_skips=sum(r<=scanned and c.evidence.id not in selected for r,c in zip(mr,matching))
        cap_skips=sum(r>scanned for r in mr)
        if i in covered:
            status="covered"
        elif i not in reached:
            status="not_reached"
        elif token_skips and cap_skips:
            status="mixed_token_and_cap"
        elif token_skips:
            status="token_budget_skip"
        elif cap_skips:
            status="candidate_cap_stop"
        else:
            raise ValueError("Inconsistent Compact admission trace")
        rows.append({"group":i,"status":status,
            "first_ranked_evidence_position":min(mr,default=None),
            "first_distinct_source_position":min((source_rank[c.evidence.source_uri] for c in matching),default=None),
            "matching_ranked_evidence_count":len(matching),
            "matching_candidates_skipped_by_tokens":token_skips,
            "matching_candidates_after_cap":cap_skips})
    return rows, {"cap_reached":cap_hit,"ranked_candidates_examined":scanned,
                  "token_skipped_candidates":scanned-len(limited),
                  "candidates_after_cap":len(candidates)-scanned}


def gold_fit_witness(groups,candidates,settings,baseline):
    """DIAGNOSTIC ONLY: construct a feasible source-group coverage witness.

    Gold is deliberately used here, after all real policy selections, never
    in the production shortlist. Only graph-reached matching evidence may
    be used. Greedy coverage per incremental actual packed cost is not an
    exact minimum-cost/maximum-coverage proof; success is a feasible witness,
    failure is inconclusive. Group coverage does not establish fact coverage.
    """
    eligible=hits(groups,[c.evidence.source_uri for c in candidates])
    kept=hits(groups,[c.evidence.source_uri for _,c,_ in baseline])
    if not eligible-kept:
        return {"attempted":False,"reason":"no reached gold group missing from baseline"}
    relevant=[(rank,c,hits(groups,[c.evidence.source_uri]))
              for rank,c in enumerate(candidates,1)]
    relevant=[x for x in relevant if x[2]]
    selected=[];taken=set();covered=set();used=0
    while eligible-covered and len(selected)<settings.evidence_candidates:
        best=None
        for rank,c,gs in relevant:
            new=gs-covered
            if not new or c.evidence.id in taken:
                continue
            alias=f"E{len(selected)+1}"
            payload=evidence_payload(c,alias)
            cost=packed_cost([p for _,_,p in selected]+[payload],settings)
            if cost>settings.evidence_context_budget:
                continue
            key=(len(new)/max(1,cost-used),len(new),-cost,-rank)
            if best is None or key>best[0]:
                best=(key,alias,c,payload,cost,new,rank)
        if best is None:
            break
        _,alias,c,payload,used,new,rank=best
        selected.append((alias,c,payload));covered.update(new);taken.add(c.evidence.id)
    lookup={c.evidence.id:j for j,c in enumerate(candidates,1)}
    return {"attempted":True,"gold_assisted_diagnostic_only":True,
            "reached_groups":sorted(eligible),"covered_groups":sorted(covered),
            "baseline_missing_reached_groups":sorted(eligible-kept),
            "all_reached_groups_fit":covered==eligible,
            "evidence_count":len(selected),"packed_tokens":used,
            "witness_evidence":[{"id":c.evidence.id,"source_uri":c.evidence.source_uri,
                                 "original_rank":lookup[c.evidence.id]} for _,c,_ in selected]}


def measure(q,candidates,limited,used,settings):
    groups=q.get("required_source_groups",[])
    reached=list(dict.fromkeys(c.evidence.source_uri for c in candidates))
    sources=list(dict.fromkeys(c.evidence.source_uri for _,c,_ in limited))
    payloads=[p for _,_,p in limited]
    if len(limited)>settings.evidence_candidates or used>settings.evidence_context_budget:
        raise ValueError("Shortlist exceeds configured limit")
    if used!=packed_cost(payloads,settings):
        raise ValueError("Packed cost mismatch")
    diagnostic,admission=group_diagnostics(groups,candidates,limited,settings.evidence_candidates)
    return {"reached":score_sources(groups,reached),
            "candidate_at_5":score_sources(groups,sources[:5]),
            "shortlist":score_sources(groups,sources),
            "shortlist_tokens":used,"shortlist_evidence_count":len(limited),
            "shortlist_source_count":len(sources),"shortlisted_sources":sources,
            "shortlisted_evidence_ids":[c.evidence.id for _,c,_ in limited],
            "missing_shortlist_groups":sorted(set(range(1,len(groups)+1))-hits(groups,sources)),
            "group_diagnostics":diagnostic,"admission":admission}


def verify_previous(q,current,old,frozen,trace):
    """Ensure the old Compact result is reproduced, not another baseline."""
    if (old["question"]!=q["question"] or old["frozen_input_sha256"]!=frozen["frozen_input_sha256"]
            or old["ranked_pool_sha256"]!=trace["ranked_digest"]):
        raise ValueError("Previous comparison input mismatch")
    ref=old["methods"]["compact"]
    for key in ("shortlist_tokens","shortlist_evidence_count","shortlist_source_count",
                "shortlisted_sources","missing_shortlist_groups"):
        if current[key]!=ref[key]:
            raise ValueError("Baseline Compact does not reproduce previous result: "+key)
    for stage in ("reached","candidate_at_5","shortlist"):
        for k in SCORES:
            a,b=current[stage][k],ref[stage][k]
            if (a is None)!=(b is None) or (a is not None and abs(a-b)>1e-6):
                raise ValueError("Baseline Compact metric mismatch: "+stage+"."+k)


def run_one(q,row,store,settings,budgets,caps,old=None):
    candidates,issues,trace,valid=rebuild_candidates(row,store,settings)
    b0,k0=settings.evidence_context_budget,settings.evidence_candidates
    base=arm_name(b0,k0)
    outcomes={};raw_arms={};selected={};times={}
    # For fixed B, the production greedy loop with a smaller K stops at a
    # prefix of the same accepted sequence. Reusing the prefix avoids running
    # the expensive exact packing loop twice. Budget levels are independent.
    order=[b0,*[b for b in budgets if b!=b0]]
    for budget in order:
        cfg_max=config(settings,budget,max(caps))
        start=time.perf_counter()
        long,used_max=shortlist(candidates,cfg_max,issues)
        times[str(budget)]={"largest_cap":max(caps),"elapsed_seconds":time.perf_counter()-start}
        for cap in caps:
            cfg=config(settings,budget,cap)
            limited=long[:cap]
            used=used_max if len(limited)==len(long) else packed_cost([p for _,_,p in limited],cfg)
            key=arm_name(budget,cap)
            selected[key]=limited
            # Only here do any gold targets enter the evaluation.
            outcomes[key]=measure(q,candidates,limited,used,cfg)
            outcomes[key]["candidate_provenance_valid"]=valid
            raw_arms[key]={"evidence":[{"alias":a,"id":c.evidence.id,"source_uri":c.evidence.source_uri}
                                     for a,c,_ in limited],
                           "packed_fragment_sha256":sha(pack_evidence([p for _,_,p in limited],"candidates",cfg)),
                           "shortlist_tokens":used}
        if budget==b0 and old is not None:
            verify_previous(q,outcomes[base],old,row,trace)
    groups=q.get("required_source_groups",[])
    witness=gold_fit_witness(groups,candidates,config(settings,b0,k0),selected[base])
    meta={"id":q["id"],"question":q["question"],"category":q.get("category"),
          "expected_status":q.get("expected_status","answerable"),
          "frozen_input_sha256":row["frozen_input_sha256"],"ranked_pool_sha256":trace["ranked_digest"],
          "ranked_evidence_count":len(candidates),"required_source_groups":groups}
    return {**meta,"arms":outcomes,"baseline_verified_against_previous":old is not None,
            "selection_runtime_by_budget":times,"gold_fit_witness":witness}, \
           {**meta,"arms":raw_arms,"gold_fit_witness":witness}


def summarize(rows,requested,budgets,caps,b0,k0):
    complete=[r for r in rows if "error" not in r]
    answerable=[r for r in complete if r["required_source_groups"]]
    base=arm_name(b0,k0)
    stats={}
    for b in budgets:
        for k in caps:
            key=arm_name(b,k)
            vals=[r["arms"][key] for r in complete]
            pairs=[(r["arms"][base],r["arms"][key]) for r in answerable]
            delta=[z["shortlist"]["recall"]-a["shortlist"]["recall"] for a,z in pairs]
            missed=Counter(g["status"] for v in vals for g in v["group_diagnostics"] if g["status"]!="covered")
            stats[key]={"budget":b,"candidate_cap":k,
                **{stage:{m:mean([v[stage][m] for v in vals]) for m in SCORES} for stage in STAGES},
                "mean_shortlist_tokens":mean([v["shortlist_tokens"] for v in vals]),
                "mean_shortlist_evidence_count":mean([v["shortlist_evidence_count"] for v in vals]),
                "mean_shortlist_source_count":mean([v["shortlist_source_count"] for v in vals]),
                "cap_reached_questions":sum(v["admission"]["cap_reached"] for v in vals),
                "candidate_provenance_valid":mean([v["candidate_provenance_valid"] for v in vals]),
                "missing_source_groups":sum(len(v["missing_shortlist_groups"]) for v in vals),
                "missing_group_reasons":dict(missed),
                "vs_baseline":{"recall_delta":mean(delta),
                    "questions_improved":sum(d>1e-12 for d in delta),
                    "questions_regressed":sum(d< -1e-12 for d in delta),
                    "questions_unchanged":sum(abs(d)<=1e-12 for d in delta),
                    "groups_recovered":sum(len(set(a["missing_shortlist_groups"])-set(z["missing_shortlist_groups"])) for a,z in pairs),
                    "groups_lost":sum(len(set(z["missing_shortlist_groups"])-set(a["missing_shortlist_groups"])) for a,z in pairs)}}
    def contrast(a,z):
        x,y=stats[a],stats[z]
        def diff(p,q):return q-p if p is not None and q is not None else None
        return {"from":a,"to":z,"recall_delta":diff(x["shortlist"]["recall"],y["shortlist"]["recall"]),
                "precision_delta":diff(x["shortlist"]["precision"],y["shortlist"]["precision"]),
                "mean_tokens_delta":diff(x["mean_shortlist_tokens"],y["mean_shortlist_tokens"])}
    witnesses=[r["gold_fit_witness"] for r in complete if r["gold_fit_witness"]["attempted"]]
    # Exploratory Pareto set: no automatic selection, no assumption of monotonic recall.
    frontier=[]
    if complete and answerable:
        for key,x in stats.items():
            dominated=False
            for other,y in stats.items():
                if key==other:continue
                a=x["shortlist"]["recall"];z=y["shortlist"]["recall"]
                t=x["mean_shortlist_tokens"];u=y["mean_shortlist_tokens"]
                if z>=a-1e-12 and u<=t and (z>a+1e-12 or u<t):
                    dominated=True;break
            if not dominated:frontier.append(key)
    return {"questions_requested":requested,"questions_processed":len(rows),
            "complete_matched_questions":len(complete),"failed_questions":len(rows)-len(complete),
            "answerable_matched_questions":len(answerable),"baseline_arm":base,
            "reached":{"recall":mean([r["arms"][base]["reached"]["recall"] for r in complete]),
                       "coverage":mean([r["arms"][base]["reached"]["coverage"] for r in complete]),
                       "required_source_groups":sum(len(r["required_source_groups"]) for r in complete),
                       "groups_not_reached":sum(g["status"]=="not_reached" for r in complete
                                                for g in r["arms"][base]["group_diagnostics"])},
            "arms":stats,
            "mean_selection_runtime_by_budget":{str(b):{
                "largest_cap":max(caps),
                "mean_latency_seconds":mean([r["selection_runtime_by_budget"][str(b)]["elapsed_seconds"]
                                               for r in complete])} for b in budgets},
            "budget_effect_at_fixed_cap":[contrast(arm_name(x,k),arm_name(y,k)) for k in caps
                                           for x,y in zip(budgets,budgets[1:])],
            "cap_effect_at_fixed_budget":[contrast(arm_name(b,x),arm_name(b,y)) for b in budgets
                                           for x,y in zip(caps,caps[1:])],
            "gold_assisted_fit_diagnostics":{"questions_attempted":len(witnesses),
                "all_reached_groups_fit_in_baseline_budget":sum(w["all_reached_groups_fit"] for w in witnesses),
                "inconclusive":sum(not w["all_reached_groups_fit"] for w in witnesses)},
            "exploratory_recall_token_pareto_arms":frontier}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark","replay","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--reference",type=Path,help="Previous compact evidence comparison report (baseline reproduction)")
    parser.add_argument("--budgets",type=int,nargs="+")
    parser.add_argument("--candidate-caps",type=int,nargs="+")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--question-id",action="append")
    a=parser.parse_args()
    if a.limit is not None and a.limit<1:parser.error("Positive limit required")
    side=details_path(a.output)
    inputs={a.benchmark.resolve(),a.replay.resolve()}
    if a.reference:inputs.add(a.reference.resolve())
    if a.output.exists() or side.exists() or any(p.resolve() in inputs for p in (side,a.output)):
        parser.error("Choose unused output and sidecar names")
    compact,raw=load_comparison(a.replay)
    bh=digest(a.benchmark);bench=json.loads(a.benchmark.read_bytes())
    if compact["benchmark"]["sha256"]!=bh:parser.error("Benchmark SHA mismatch")
    qs=bench["questions"] if isinstance(bench,dict) else bench
    if isinstance(bench,dict) and bench.get("article_source_map") is not None:parser.error("Source-group benchmark required")
    if a.question_id:
        ids=set(a.question_id);qs=[q for q in qs if q["id"] in ids]
        if {q["id"] for q in qs}!=ids:parser.error("Unknown question ID")
    if a.limit:qs=qs[:a.limit]
    if not qs:parser.error("No questions selected")
    archive={r["id"]:r for r in raw["rows"]};report={r["id"]:r for r in compact["results"]}
    if len(archive)!=len(raw["rows"]) or len(report)!=len(compact["results"]) or len({q["id"] for q in qs})!=len(qs):
        parser.error("Duplicate archived or benchmark IDs")
    reference={}
    if a.reference:
        previous=json.loads(a.reference.read_bytes())
        if (previous.get("schema_version")!="legal-graphrag-evidence-comparison.v1"
                or previous.get("execution_integrity",{}).get("status")!="complete"):
            parser.error("Expected completed evidence comparison report")
        for key in ("dataset_fingerprint","index_id","frozen_comparison_settings"):
            if previous.get(key)!=raw.get(key):parser.error("Previous comparison metadata mismatch: "+key)
        if (previous["benchmark"]["sha256"]!=bh or previous["replay"]["sha256"]!=digest(a.replay)
                or previous["replay"]["audit_sha256"]!=compact["audit"]["sha256"]):
            parser.error("Previous comparison replay identity mismatch")
        reference={r["id"]:r for r in previous["results"]}
        if len(reference)!=len(previous["results"]):parser.error("Duplicate previous comparison IDs")
    for q in qs:
        i=q["id"]
        if i not in archive or i not in report or "C_adaptive_sparql" not in archive[i].get("methods",{}):
            parser.error("Missing completed adaptive SPARQL result: "+i)
        if report[i]["question"]!=q["question"] or report[i]["frozen_input_sha256"]!=archive[i]["frozen_input_sha256"]:
            parser.error("Question or frozen input mismatch")
        if a.reference and (i not in reference or "compact" not in reference[i].get("methods",{})):
            parser.error("Missing prior Compact question: "+i)
    b0=raw["frozen_comparison_settings"]["evidence_context_budget"]
    k0=raw["frozen_comparison_settings"]["evidence_candidates"]
    budgets,caps=design(b0,k0,a.budgets,a.candidate_caps)
    settings=Settings(legal_mode=True,evidence_ranking_mode="graph_only",semantic_traversal_enabled=True,
                      paired_semantic_ablation=False,traversal_backend="sparql",evidence_policy="legacy",evidence_ordering="original",
                      evidence_context_budget=b0,evidence_candidates=k0)
    mismatch=[k for k in CONFIG_KEYS if raw["frozen_comparison_settings"].get(k)!=getattr(settings,k)]
    if mismatch:parser.error("Archived settings differ: "+", ".join(mismatch))
    if raw["embedding_model"]!=settings.openai_embedding_model:parser.error("Embedding model identity mismatch")
    store,validation,_=prepare_graph(settings)
    if not validation["usable"] or store.profile.fingerprint!=raw["dataset_fingerprint"]:
        parser.error("Unusable KG or KG fingerprint mismatch")
    if isinstance(bench,dict) and bench.get("expected_kg_fingerprint") not in (None,store.profile.fingerprint):
        parser.error("Benchmark KG fingerprint mismatch")
    if index_identity(store,settings,settings.openai_embedding_model)!=raw["index_id"]:
        parser.error("Prepared profile/text-window/tokenizer identity mismatch")
    metadata={"schema_version":SCHEMA,"created_at_utc":now(),"mode":"graph_only",
              "traversal_backend":"sparql","frontier_policy":"adaptive","evidence_policy":"compact",
              "benchmark":compact["benchmark"],"dataset_fingerprint":store.profile.fingerprint,"index_id":raw["index_id"],
              "frozen_comparison_settings":raw["frozen_comparison_settings"],
              "comparison_grid":{"budgets":budgets,"candidate_caps":caps,"baseline_arm":arm_name(b0,k0),
                                 "all_other_settings_frozen":True},
              "replay":{"path":str(a.replay),"sha256":digest(a.replay),"audit_sha256":compact["audit"]["sha256"],
                        "reference_path":str(a.reference) if a.reference else None,
                        "reference_sha256":digest(a.reference) if a.reference else None,
                        "llm_calls":0,"embedding_calls":0,"index_calls":0,"sparql_calls":0},
              "notes":{"actual_latency_measured_per_budget_at_largest_cap":True,
                       "smaller_caps_are_exact_prefixes":True,
                       "gold_fit_witness_diagnostic_only":True,
                       "pareto_frontier_exploratory_not_an_automatic_runtime_choice":True}}
    rows=[];audits=[]
    def checkpoint(complete):
        summary=summarize(rows,len(qs),budgets,caps,b0,k0)
        write_json(side,{**metadata,"rows":audits})
        write_json(a.output,display_numbers({**metadata,
            "execution_integrity":{"status":"complete" if complete else "running","common_ranked_pool":True,
                "checkpoint_resume_enabled":False,"baseline_reference_requested":bool(a.reference)},
            "summary":summary,"results":rows,"audit":{"details_file":side.name,"sha256":digest(side)}}))
    for q in qs:
        try:
            out,audit=run_one(q,archive[q["id"]],store,settings,budgets,caps,reference.get(q["id"]))
            rows.append(out);audits.append(audit)
        except Exception as exc:
            rows.append({"id":q["id"],"question":q["question"],"category":q.get("category"),
                         "error":f"{type(exc).__name__}: {str(exc)[:500]}"})
        print(f"{len(rows)}/{len(qs)} {q['id']} "+("error" if "error" in rows[-1] else "ok"),flush=True)
        checkpoint(False)
    checkpoint(True)
    print(json.dumps(display_numbers(summarize(rows,len(qs),budgets,caps,b0,k0)),ensure_ascii=False,indent=2))
    if len(audits)!=len(qs):raise SystemExit("Some matched comparisons failed; inspect report")


if __name__=="__main__":
    main()
