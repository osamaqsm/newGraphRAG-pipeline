"""Run one frozen benchmark; text baselines are isolated from production retrieval."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
from app.config import Settings
from app.pipeline import LegalGraphRAG
from evaluation.fact_judge import judge_answer,judge_summary,judge_category_summary,JUDGE_VERSION
from evaluation.scope_rubric import load_scope_rubric
from evaluation import judge_v4, reference_judge
from evaluation.reference_provider import ReferenceProvider
from evaluation.provenance import validate_paths
from evaluation.text_baselines import TextBaseline
from evaluation.historical_metrics import historical_metrics,summarize_historical
from evaluation.result_format import save_report,details_path,now

def score_sources(gold,actual):
    actual=list(dict.fromkeys(actual));groups=[set(g) for g in gold]
    relevant=set().union(*groups) if groups else set()
    return {"recall":sum(bool(g&set(actual)) for g in groups)/len(groups) if groups else None,
            "precision":(sum(x in relevant for x in actual)/len(actual) if actual else 0.) if groups else None,
            "mrr":next((1/(i+1) for i,x in enumerate(actual) if x in relevant),0.) if groups else None,
            "coverage":all(bool(g&set(actual)) for g in groups) if groups else None}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--mode",choices=["legal","adaptive","graph_only","graph_only_no_semantic","graph_constrained_hybrid","semantic_text","hybrid_text"],default="legal")
    ap.add_argument("--traversal",choices=["python","sparql"],help="Graph traversal backend (default: settings)")
    ap.add_argument("--evidence-policy",choices=["legacy","compact","coverage","path_coverage"],help="Evidence ranking/packing policy")
    ap.add_argument("--evidence-ordering",choices=["original","source_graph","source_hybrid"],help="Ordering of graph-reached evidence; source_hybrid requires graph_constrained_hybrid mode")
    ap.add_argument("--scope-rubric",type=Path,help="Frozen optional question-scoped criteria; original gold scored too")
    ap.add_argument("--atomic-rubric",type=Path,help="Use V4 atomic evaluation with frozen question scope")
    ap.add_argument("--reference-rubric",type=Path,help="Use independent reference-grounded evaluation")
    ap.add_argument("--verify-model");ap.add_argument("--verify-provider")
    ap.add_argument("--judge-model");ap.add_argument("--judge-provider");ap.add_argument("--limit",type=int)
    ap.add_argument("--paired-semantic-ablation",action="store_true",
                    help="Compare retrieval with and without semantic edges using exactly the same plan and seeds")
    ap.add_argument("--question-id",action="append",help="Run only the specified benchmark ID(s)")
    ap.add_argument("--results-format",choices=["compact","full"],default="compact",help="Readable results + full audit sidecar, or original full JSON")
    args=ap.parse_args()
    if args.output.exists() or (args.results_format=="compact" and details_path(args.output).exists()):ap.error("Choose unused result and sidecar names")
    if args.output.resolve()==args.benchmark.resolve() or (args.results_format=="compact" and details_path(args.output).resolve()==args.benchmark.resolve()):ap.error("Output must not overwrite benchmark")
    created_at=now()
    if args.paired_semantic_ablation and args.mode!="graph_only":
        ap.error("--paired-semantic-ablation requires --mode graph_only")
    data=json.loads(args.benchmark.read_text(encoding="utf-8"));questions=data["questions"] if isinstance(data,dict) else data
    source_map=data.get("article_source_map") if isinstance(data,dict) else None
    if args.scope_rubric and (source_map is not None or not args.judge_model):
        ap.error("--scope-rubric requires a fact-based benchmark and --judge-model")
    try:scope,scope_meta=load_scope_rubric(args.scope_rubric,args.benchmark)
    except (ValueError,KeyError,OSError) as exc:ap.error(str(exc))
    if args.atomic_rubric and (args.scope_rubric or source_map is not None or not args.judge_model):
        ap.error("--atomic-rubric requires a fact benchmark and judge model, and replaces --scope-rubric")
    if (args.verify_provider or args.verify_model) and not args.atomic_rubric:
        ap.error("Verifier settings require --atomic-rubric")
    try:atomic,atomic_meta=judge_v4.load_rubric(args.atomic_rubric,args.benchmark) if args.atomic_rubric else ({},None)
    except (ValueError,KeyError,OSError) as exc:ap.error(str(exc))
    if args.reference_rubric and (args.atomic_rubric or args.scope_rubric or source_map is not None or not args.judge_model):
        ap.error("--reference-rubric requires a fact benchmark and judge model; mutually exclusive with prior rubrics")
    try:reference,reference_meta=reference_judge.load_rubric(args.reference_rubric,args.benchmark) if args.reference_rubric else ({},None)
    except (ValueError,KeyError,OSError) as exc:ap.error(str(exc))
    if reference_meta and args.judge_provider not in (None,"openai"):ap.error("Reference judge v1 supports OpenAI only")
    if reference_meta and args.output.exists():ap.error("Choose a new output file")
    if args.evidence_policy in ("coverage","path_coverage") and not args.mode.startswith("graph_only"):ap.error("Coverage policy requires graph_only")
    if args.evidence_ordering=="source_hybrid" and args.mode!="graph_constrained_hybrid":
        ap.error("Use --mode graph_constrained_hybrid for source-text ordering")
    if args.mode=="graph_constrained_hybrid" and args.evidence_ordering not in (None,"source_hybrid"):
        ap.error("graph_constrained_hybrid requires source_hybrid ordering")
    if args.evidence_ordering=="source_graph" and not args.mode.startswith("graph_only"):
        ap.error("source_graph requires a graph_only mode")
    ordering=args.evidence_ordering or ("source_hybrid" if args.mode=="graph_constrained_hybrid" else "original")
    packing=args.evidence_policy or ("compact" if ordering!="original" else None)
    if ordering!="original" and packing!="compact":ap.error("Source ordering requires compact packing")
    s=Settings(legal_mode=args.mode!="adaptive", evidence_ranking_mode="graph_only" if args.mode.startswith("graph_only") or args.mode=="graph_constrained_hybrid" else "hybrid",
               evidence_ordering=ordering,
               semantic_traversal_enabled=args.mode!="graph_only_no_semantic",paired_semantic_ablation=args.paired_semantic_ablation,
               **({"traversal_backend":args.traversal} if args.traversal else {}),
               **({"evidence_policy":packing} if packing else {}))
    if args.mode.endswith("_text") and s.traversal_backend=="sparql":
        ap.error("--traversal sparql requires a graph retrieval mode")
    cls=TextBaseline if args.mode.endswith("_text") else LegalGraphRAG
    p=cls.from_settings(s)
    if isinstance(p,TextBaseline):p.mode=args.mode
    judge=None;verifier=None
    if reference_meta:
        judge=ReferenceProvider(s,"openai",args.judge_model)
    elif args.judge_model:
        from app.llm.llm_provider import build_pipeline_llm
        judge=build_pipeline_llm(s.model_copy(update={"pipeline_llm_model":args.judge_model,"pipeline_llm_provider":args.judge_provider or s.pipeline_llm_provider}))
        if args.atomic_rubric and (args.verify_model or args.verify_provider):
            verifier=build_pipeline_llm(s.model_copy(update={"pipeline_llm_model":args.verify_model or args.judge_model,"pipeline_llm_provider":args.verify_provider or args.judge_provider or s.pipeline_llm_provider}))
    expected_fingerprint=data.get("expected_kg_fingerprint") if isinstance(data,dict) else None
    if expected_fingerprint and expected_fingerprint!=p.store.profile.fingerprint:
        p.close()
        if judge and hasattr(judge,"close"):judge.close()
        if verifier and hasattr(verifier,"close"):verifier.close()
        raise SystemExit("Benchmark KG fingerprint differs; configure the exact original KG before evaluation.")
    run_meta={"mode":args.mode,"dataset_fingerprint":p.store.profile.fingerprint,
              "benchmark_sha256":hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
              "benchmark_original_sha256":data.get("original_benchmark_sha256") if isinstance(data,dict) else None,
              "pipeline_provider":s.pipeline_llm_provider,"pipeline_model":s.pipeline_llm_model,
              "embedding_model":s.openai_embedding_model,
              "judge_provider":"openai" if reference_meta else (args.judge_provider or s.pipeline_llm_provider if args.judge_model else None),
              "judge_model":args.judge_model,
              "article_projection":bool(source_map),
              "evidence_ranking_mode":s.evidence_ranking_mode,
              "evidence_policy":s.evidence_policy,
              "evidence_ordering":s.evidence_ordering,
              "source_text_similarity_used":s.evidence_ranking_mode=="hybrid" or s.evidence_ordering=="source_hybrid",
              "semantic_traversal_enabled":s.semantic_traversal_enabled,
              "traversal_backend":s.traversal_backend if not args.mode.endswith("_text") else None,
              "judge_rubric":"historical" if source_map is not None else reference_judge.VERSION if reference_meta else judge_v4.VERSION if atomic_meta else JUDGE_VERSION,
              "reference_rubric":reference_meta,
              "atomic_rubric":atomic_meta,
              "verify_model":(args.verify_model or args.judge_model) if atomic_meta else None,
              "verify_provider":(args.verify_provider or args.judge_provider or s.pipeline_llm_provider) if atomic_meta else None,
              "scope_rubric":scope_meta,
              "index_backend":s.index_backend,
              "retrieval_config":s.model_dump(include={
                  "legal_mode","traversal_backend","evidence_policy","evidence_ordering","semantic_traversal_enabled","paired_semantic_ablation","answer_repair_enabled","descriptor_char_budget","evidence_window_tokens","evidence_window_overlap",
                  "vector_candidates","bm25_candidates","rrf_k","graph_seeds_per_issue","beam_width",
                  "max_semantic_hops","dependency_depth","max_reference_depth","max_structural_depth",
                  "path_decay","max_edges_per_issue","max_dependency_nodes","max_source_expansions",
                  "paths_per_evidence","evidence_candidates","evidence_context_budget","max_atomic_issues",
                  "planner_max_output_tokens","reranker_max_output_tokens","generator_max_output_tokens",
                  "verifier_max_output_tokens"
              })}
    if args.question_id:
        requested=set(args.question_id);questions=[q for q in questions if q["id"] in requested]
        if {q["id"] for q in questions}!=requested:
            p.close()
            if judge and hasattr(judge,"close"):judge.close()
            if verifier and hasattr(verifier,"close"):verifier.close()
            raise SystemExit("Unknown benchmark question ID")
    if args.limit:questions=questions[:args.limit]
    rows=[]
    try:
        for q in questions:
            t=time.perf_counter()
            try:
                result=p.ask(q["question"],include_debug=True)
                gold=q.get("required_source_groups",[])
                ranked=[v["evidence"]["source_uri"] for v in result["retrieval"].get("candidate_pool",[])]
                selected=[v["evidence"]["source_uri"] for v in result["retrieval"]["selected"]]
                citations=[v["source_uri"] for v in result["citations"]]
                expected=q.get("expected_status","answerable")
                row={"id":q["id"],"question":q["question"],"status":result["status"],"expected_status":expected,"category":q.get("category"),"latency_seconds":time.perf_counter()-t,
                     "candidate_at_5":score_sources(gold,list(dict.fromkeys(ranked))[:5]),"shortlist":score_sources(gold,ranked),
                     "selected":score_sources(gold,selected),"citations":score_sources(q.get("required_citation_groups",gold),citations),
                     "abstention_correct":(result["status"]=="insufficient_evidence") if expected=="unanswerable" else (result["status"]!="insufficient_evidence"),
                     "graph_provenance_valid":None,
                     "llm_calls":result["retrieval"]["diagnostics"]["llm_calls"],"embedding_input_tokens":result["retrieval"]["diagnostics"]["embedding_input_tokens"],"result":result}
                if not args.mode.endswith("_text"):
                    row.update(validate_paths(p.store,result,s.semantic_traversal_enabled))
                paired=result["retrieval"]["diagnostics"].get("paired_semantic_ablation")
                if paired:
                    with_edges=paired["with_semantic"];without_edges=paired["without_semantic"]
                    a=set(with_edges["ranked_evidence_ids"]);b=set(without_edges["ranked_evidence_ids"])
                    row["paired_semantic_ablation"]={"same_plan_and_seeds":True,
                        "with_semantic":score_sources(gold,with_edges["shortlist_source_uris"]),
                        "without_semantic":score_sources(gold,without_edges["shortlist_source_uris"]),
                        "additional_reached_evidence":len(a-b),"lost_reached_evidence":len(b-a)}
                # A failed judge must not erase an already completed retrieval or answer.
                try:
                    if source_map is not None:
                        row["historical"]=historical_metrics(q,result,source_map,judge)
                    elif judge and reference_meta:
                        row["judge"]=reference_judge.evaluate(q,result,reference[q["id"]],judge)
                    elif judge:
                        row["judge"]=judge_v4.evaluate(q,result,atomic[q["id"]],judge,verifier) if atomic_meta else judge_answer(q,result,judge,scope.get(q["id"]))
                except Exception as exc:
                    row["judge_error"]=f"{type(exc).__name__}: {exc}"
                rows.append(row)
            except Exception as exc:
                rows.append({"id":q["id"],"question":q["question"],"expected_status":q.get("expected_status","answerable"),"category":q.get("category"),"error":f"{type(exc).__name__}: {exc}"})
            print(f"{len(rows)}/{len(questions)} {q['id']} {rows[-1].get('status','error')}",flush=True)
            # Checkpoint the evaluation; no silent skipping of failed cases.
            args.output.parent.mkdir(parents=True,exist_ok=True)
            save_report(args.output,{**run_meta,"rows":rows},data,args.benchmark,created_at=created_at,requested=len(questions),complete=False,full=args.results_format=="full")
        ok=[r for r in rows if "error" not in r]
        summary={"total":len(rows),"completed":len(ok),"errors":len(rows)-len(ok),
                 "judge_errors":sum("judge_error" in r for r in ok),
                 "answer_repairs_attempted":sum(bool(r["result"].get("answer_repair",{}).get("attempted")) for r in ok),
                 "answer_repairs_adopted":sum(bool(r["result"].get("answer_repair",{}).get("adopted")) for r in ok)}
        for name in ["candidate_at_5","shortlist","selected","citations"]:
            for metric in ["recall","precision","mrr","coverage"]:
                vals=[r[name][metric] for r in ok if r[name][metric] is not None]
                summary[f"{name}_{metric}"]=statistics.mean(vals) if vals else None
        for field in ["abstention_correct","graph_provenance_valid","candidate_provenance_valid","selected_provenance_valid","latency_seconds"]:
            vals=[r[field] for r in ok if r.get(field) is not None];summary[field]=statistics.mean(vals) if vals else None
        for token_key in ["input_tokens","output_tokens"]:
            summary["mean_llm_"+token_key]=statistics.mean(sum(c.get(token_key,0) or 0 for c in r["llm_calls"]) for r in ok) if ok else None
        emb=[r["embedding_input_tokens"] for r in ok if r["embedding_input_tokens"] is not None]
        summary["mean_embedding_input_tokens"]=statistics.mean(emb) if emb else None
        paired=[r["paired_semantic_ablation"] for r in ok if "paired_semantic_ablation" in r]
        if paired:
            paired_answerable=[x for x in paired if x["with_semantic"]["recall"] is not None]
            summary["paired_semantic_ablation"]={"questions":len(paired),"answerable_questions":len(paired_answerable)}
            for side in ("with_semantic","without_semantic"):
                summary["paired_semantic_ablation"][side+"_shortlist_recall"]=(statistics.mean(x[side]["recall"] for x in paired_answerable) if paired_answerable else None)
                summary["paired_semantic_ablation"][side+"_shortlist_coverage"]=(statistics.mean(x[side]["coverage"] for x in paired_answerable) if paired_answerable else None)
            for k in ("additional_reached_evidence","lost_reached_evidence"):
                summary["paired_semantic_ablation"]["mean_"+k]=statistics.mean(x[k] for x in paired)
        if source_map is not None:
            summary["historical_article_comparison"]=summarize_historical(rows)
        elif judge and reference_meta:
            summary.pop("judge_errors",None)
            summary.pop("abstention_correct",None)
            summary["evaluation"]=reference_judge.summary(rows)
        elif judge and atomic_meta:
            summary.pop("judge_errors",None)
            summary.pop("abstention_correct",None)
            summary["evaluation"]=judge_v4.summary(rows)
            summary["evaluation_by_category"]=judge_v4.breakdown(rows)
        elif judge:
            summary.update(judge_summary(rows))
            summary["judge_by_category"]=judge_category_summary(rows)
            summary["status_based_abstention_accuracy"]=summary["abstention_correct"]
        save_report(args.output,{**run_meta,"summary":summary,"rows":rows},data,args.benchmark,created_at=created_at,requested=len(questions),complete=True,full=args.results_format=="full")
        print(json.dumps(summary,indent=2))
    finally:
        p.close()
        if judge and hasattr(judge,"close"):judge.close()
        if verifier and hasattr(verifier,"close"):verifier.close()
if __name__=="__main__":main()
