"""Readable result reports; the unmodified full evidence audit stays in a sidecar."""
import argparse
import hashlib
import json
import os
import statistics
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "legal-graphrag-evaluation.v1"
METRICS = ("correctness", "completeness", "faithfulness", "answer_accuracy", "abstention_accuracy")
STAGES = ("candidate_at_5", "shortlist", "selected", "citations")
SCORES = ("recall", "precision", "mrr", "coverage")


def now():
    return datetime.now(timezone.utc).isoformat()


def mean(values):
    vals = [x for x in values if x is not None]
    return statistics.mean(vals) if vals else None


def display_numbers(value):
    """Round only presentation floats; full audit keeps original precision."""
    if isinstance(value,float):return round(value,6)
    if isinstance(value,dict):return {k:display_numbers(v) for k,v in value.items()}
    if isinstance(value,list):return [display_numbers(v) for v in value]
    return value


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def details_path(output):
    p = Path(output)
    return p.with_name(p.stem + ".details.json")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".evaluation-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_archive(path):
    """Accept a legacy raw archive or a verified compact report and its sidecar."""
    path = Path(path)
    data = json.loads(path.read_bytes())
    if data.get("schema_version") != SCHEMA:
        return data
    audit = data["audit"]
    name = audit["details_file"]
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid audit sidecar name")
    side = path.parent / name
    if digest(side) != audit["sha256"]:
        raise ValueError("Audit sidecar checksum mismatch")
    raw = json.loads(side.read_bytes())
    if raw.get("benchmark_sha256") != data["benchmark"]["sha256"]:
        raise ValueError("Audit benchmark mismatch")
    if raw.get("dataset_fingerprint") != data.get("dataset_fingerprint"):
        raise ValueError("Audit KG mismatch")
    return raw


def source_uris(items):
    return list(dict.fromkeys(x["evidence"]["source_uri"] for x in items))


def missing_groups(groups, actual):
    actual = set(actual)
    return [i for i, g in enumerate(groups, 1) if not actual.intersection(g)]


def compact_row(r, q):
    result = r.get("result", {})
    out = {k:r.get(k, q.get(k)) for k in ("id","question","category","expected_status")}
    if "reference_answer" in q:
        out["reference_answer"] = q["reference_answer"]
    if "error" in r:
        return {**out, "status":"error", "error":r["error"]}
    out.update(status=r.get("status"), answer=result.get("answer"))
    rr = result.get("retrieval", {})
    shortlist = source_uris(rr.get("candidate_pool", []))
    selected = source_uris(rr.get("selected", []))
    groups = q.get("required_source_groups", [])
    out["retrieval"] = {**{k:r[k] for k in STAGES if k in r},
        "required_source_groups":groups, "shortlisted_sources":shortlist,
        "selected_sources":selected,
        "missing_shortlist_groups":missing_groups(groups, shortlist),
        "missing_selected_groups":missing_groups(groups, selected)}
    out["citations"] = [{k:c[k] for k in ("citation","source_uri","locator","quotes") if k in c}
                        for c in result.get("citations", [])]
    out["provenance"] = {k:r.get(k) for k in
        ("candidate_provenance_valid","selected_provenance_valid","graph_provenance_valid")}
    j = r.get("judge")
    if j:
        out["generation"] = {k:j[k] for k in ("status", *METRICS) if k in j}
        verdict = (j.get("review") or {}).get("verdict") or {}
        for k in ("reason_ar", "missing_required_facts", "incorrect_required_facts"):
            if k in verdict:
                out["generation"][k] = verdict[k]
    if "historical" in r:
        out["historical"] = r["historical"]
    if "judge_error" in r:
        out["judge_error"] = r["judge_error"]
    out["latency_seconds"] = r.get("latency_seconds")
    out["usage"] = {k:sum(c.get(k,0) or 0 for c in r.get("llm_calls",[]))
                    for k in ("input_tokens","output_tokens")}
    out["usage"]["embedding_input_tokens"] = r.get("embedding_input_tokens")
    out["usage"]["judge"] = (j.get("review") or {}).get("usage") if j else None
    return out


def make_report(raw, benchmark_data, benchmark_path, output, *, created_at, requested, complete):
    original = raw.get("summary", {})
    rows = raw["rows"]
    qs = benchmark_data.get("questions", []) if isinstance(benchmark_data,dict) else benchmark_data
    qmap = {q["id"]:q for q in qs}
    ok = [r for r in rows if "error" not in r]
    evaluated = original.get("evaluation", {})
    retrieval = {stage:{key:original.get(f"{stage}_{key}") for key in SCORES}
                 for stage in ("candidate_at_5","shortlist","selected")}
    retrieval["candidate_provenance_valid"] = original.get("candidate_provenance_valid")
    retrieval["selected_provenance_valid"] = original.get("selected_provenance_valid")
    generation = {k:evaluated.get(k, original.get(k)) for k in METRICS}
    generation.update(citation_recall=original.get("citations_recall"),
                      citation_precision=original.get("citations_precision"),
                      citation_provenance_valid=original.get("graph_provenance_valid"),
                      judged_questions=evaluated.get("judged"),
                      needs_review=evaluated.get("needs_review"),
                      denominators=evaluated.get("denominators"),
                      answer_repairs_attempted=original.get("answer_repairs_attempted"),
                      answer_repairs_adopted=original.get("answer_repairs_adopted"))
    by_type = defaultdict(list)
    for r in rows:
        by_type[r.get("category") or qmap.get(r["id"],{}).get("category") or "unspecified"].append(r)
    breakdown = {}
    for category, records in by_type.items():
        judged = [r["judge"] for r in records if r.get("judge",{}).get("status")=="judged"]
        # The simple judge includes unsuccessful/unevaluated rows in its accuracy denominator.
        accuracy = (sum(r.get("judge",{}).get("answer_accuracy") is True for r in records)/len(records)
                    if complete and raw.get("judge_rubric")=="simple_legal_judge_v1" and raw.get("judge_model")
                    else mean([j.get("answer_accuracy") for j in judged]))
        breakdown[category] = {"count":len(records), "completed":sum("error" not in r for r in records),
                              "end_to_end_success_rate":accuracy,
                              "shortlist_recall":mean([r.get("shortlist",{}).get("recall") for r in records]),
                              "selected_recall":mean([r.get("selected",{}).get("recall") for r in records])}
    model={"provider":raw.get("pipeline_provider"), "model":raw.get("pipeline_model")}
    is_text = str(raw.get("mode","")).endswith("_text")
    stages = (("answer_generator", "citation_verifier", "answer_repair") if is_text else
              ("query_planner","evidence_selector","answer_generator","citation_verifier","answer_repair"))
    models = {stage:model for stage in stages}
    models["embedding"]={"provider":"openai","model":raw.get("embedding_model")}
    if raw.get("judge_model"):
        models["judge"]={"provider":raw.get("judge_provider"),"model":raw.get("judge_model")}
    b = benchmark_data if isinstance(benchmark_data,dict) else {}
    summary={"questions_requested":requested, "questions_completed":len(ok),
             "questions_failed_to_run":len(rows)-len(ok), "questions_processed":len(rows),
             "end_to_end_success_rate":generation["answer_accuracy"],
             "retrieval":retrieval, "generation":generation,
             "mean_latency_seconds":original.get("latency_seconds"),
             "mean_tokens":{k:original.get("mean_"+k) for k in
                 ("llm_input_tokens","llm_output_tokens","embedding_input_tokens")},
             "by_test_type":breakdown}
    if "historical_article_comparison" in original:
        summary["historical_article_comparison"]=original["historical_article_comparison"]
    if "paired_semantic_ablation" in original:
        summary["paired_semantic_ablation"]=original["paired_semantic_ablation"]
    return {"schema_version":SCHEMA, "created_at_utc":created_at,
            "model_name":model["model"], "provider":model["provider"],
            "run_index":1, "runs_requested":1, "judge_model":raw.get("judge_model"),
            "mode":raw.get("mode"),"traversal_backend":raw.get("traversal_backend","python" if not is_text else None),
            "evidence_policy":raw.get("evidence_policy","legacy"),
            "evidence_ordering":raw.get("evidence_ordering","original"),
            "source_text_similarity_used":raw.get("source_text_similarity_used"), 
            "dataset_fingerprint":raw.get("dataset_fingerprint"),
            "execution_integrity":{"status":"complete" if complete else "running",
                "checkpoint_written":True, "checkpoint_resume_enabled":False,
                "full_audit_preserved":True},
            "pipeline_models":models,
            "frozen_comparison_settings":{**raw.get("retrieval_config",{}),
                "evidence_ranking_mode":raw.get("evidence_ranking_mode"),
                "index_backend":raw.get("index_backend"),"judge_rubric":raw.get("judge_rubric"),
                "reference_rubric":raw.get("reference_rubric") or (raw.get("reference_config") or {}).get("rubric")},
            "benchmark":{"name":b.get("name"), "version":b.get("version"),
                         "sha256":raw.get("benchmark_sha256"),"path":str(benchmark_path),"frozen":True},
            "summary":summary, "results":[compact_row(r,qmap.get(r["id"],{})) for r in rows],
            "audit":{"details_file":details_path(output).name,"sha256":digest(details_path(output))}}


def save_report(output, raw, benchmark_data, benchmark_path, *, created_at, requested, complete, full=False):
    if full:
        write_json(output,raw)
        return
    # Full audit first so the compact report can never describe an unwritten audit.
    write_json(details_path(output),raw)
    write_json(output,display_numbers(make_report(raw,benchmark_data,benchmark_path,output,
                                  created_at=created_at,requested=requested,complete=complete)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("input","benchmark","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or details_path(a.output).exists() or a.output.resolve() in {a.input.resolve(),a.benchmark.resolve()}:
        p.error("Choose unused output and sidecar names")
    raw=load_archive(a.input)
    if raw.get("benchmark_sha256")!=digest(a.benchmark):
        p.error("Archive benchmark hash mismatch")
    b=json.loads(a.benchmark.read_bytes())
    complete=bool(raw.get("summary"))
    save_report(a.output,raw,b,a.benchmark,created_at=now(),requested=len(raw["rows"]),complete=complete)

if __name__=="__main__":
    main()
