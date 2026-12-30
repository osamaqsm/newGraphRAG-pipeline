"""Run V4 on archived answers only, with safe checkpoints and optional reference review."""
import argparse
import hashlib
import json
from pathlib import Path
from app.config import Settings
from app.llm.llm_provider import build_pipeline_llm
from evaluation.judge_v4 import VERSION, load_rubric, evaluate, summary, breakdown


def digest_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def add_model_args(p):
    p.add_argument("--judge-provider", required=True)
    p.add_argument("--judge-model", required=True)
    p.add_argument("--verify-provider", help="Optional different verifier provider")
    p.add_argument("--verify-model", help="Optional different verifier model; default separate call to primary model")


def models(args):
    primary = build_pipeline_llm(Settings(pipeline_llm_provider=args.judge_provider,
                                         pipeline_llm_model=args.judge_model))
    try:
        verifier = (build_pipeline_llm(Settings(
            pipeline_llm_provider=args.verify_provider or args.judge_provider,
            pipeline_llm_model=args.verify_model or args.judge_model))
            if args.verify_model or args.verify_provider else primary)
    except Exception:
        close_models(primary)
        raise
    return primary, verifier


def close_models(*llms):
    for llm in {id(x): x for x in llms if x is not None}.values():
        if hasattr(llm, "close"):
            llm.close()


def compare_review(rows, path, rubric_meta):
    ref = json.loads(path.read_text(encoding="utf-8"))
    if (ref.get("benchmark_sha256") != rubric_meta["benchmark_sha256"]
            or ref.get("rubric_sha256") != rubric_meta["sha256"]):
        raise ValueError("Reference review is not bound to this rubric.")
    byid = {r["id"]: r for r in ref["rows"]}
    if len(byid) != len(ref["rows"]):
        raise ValueError("Duplicate reference-review IDs.")
    disagreements = []
    compared = 0
    for row in rows:
        qid = row["id"]
        if qid not in byid or digest_json(row["result"]) != byid[qid]["result_sha256"]:
            raise ValueError(f"Reference review not for this exact archived answer: {qid}")
        expected = byid[qid]["expected"]
        judged = row.get("judge", {})
        fields = [k for k,v in expected.items() if judged.get(k) != v]
        if judged.get("status") != "judged":
            fields = ["unresolved"]
        else:
            compared += 1
            if {f["id"]: f["state"] for f in judged["facts"]} != byid[qid]["states"]:
                fields.append("atomic_facts")
        if fields:
            disagreements.append({"id": qid, "fields": fields, "reference_note": byid[qid]["note"]})
    return {"description": ref["description"], "compared": compared,
            "disagreements": disagreements}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--rubric", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-review", type=Path, help="Optional provisional archived-answer review; never sent to judge")
    p.add_argument("--resume", action="store_true", help="Resume interrupted output with the same inputs and models")
    add_model_args(p)
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("Output cannot overwrite the original run.")
    if args.output.exists() != args.resume:
        p.error("Use a new output, or --resume with an existing interrupted output.")
    try:
        atoms, meta = load_rubric(args.rubric, args.benchmark)
        benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
        cases = {q["id"]:q for q in (benchmark["questions"] if isinstance(benchmark,dict) else benchmark)}
        original = json.loads(args.input.read_text(encoding="utf-8"))
        if original.get("benchmark_sha256") != meta["benchmark_sha256"]:
            raise ValueError("Archived benchmark hash differs.")
        if isinstance(benchmark,dict) and benchmark.get("expected_kg_fingerprint") not in (None, original.get("dataset_fingerprint")):
            raise ValueError("Archived KG fingerprint differs.")
        if len({r["id"] for r in original["rows"]}) != len(original["rows"]) or any(
                r["id"] not in cases or r["question"] != cases[r["id"]]["question"] for r in original["rows"]):
            raise ValueError("Archived questions do not match the benchmark.")
        if args.reference_review:
            # Preflight the exact answer hashes before spending judge tokens.
            compare_review(original["rows"], args.reference_review, meta)
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
    config = {"version": VERSION, "rubric": meta, "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "judge_provider": args.judge_provider, "judge_model": args.judge_model,
              "verify_provider": args.verify_provider or args.judge_provider,
              "verify_model": args.verify_model or args.judge_model}
    if args.resume:
        output = json.loads(args.output.read_text(encoding="utf-8"))
        if output.get("v4_config") != config or output.get("v4_complete"):
            p.error("Only an interrupted run with identical inputs and judge config can be resumed.")
        if [r["id"] for r in output["rows"]] != [r["id"] for r in original["rows"]] or any(
                r.get("result") != old.get("result") for r,old in zip(output["rows"], original["rows"])):
            p.error("Checkpoint rows do not match original answers.")
    else:
        output = original
        output["previous_summary"] = output.get("summary", {})
        output["summary"] = {k:v for k,v in output["previous_summary"].items()
                             if not k.startswith("judge_") and k not in ("evaluation", "evaluation_by_category",
                                                                       "abstention_correct", "status_based_abstention_accuracy")}
        output["previous_judge_rubric"] = output.get("judge_rubric")
        output.update(judge_rubric=VERSION, v4_config=config, v4_complete=False,
                      judge_provider=args.judge_provider, judge_model=args.judge_model)
        for r in output["rows"]:
            if "judge" in r:
                r["previous_judge"] = r.pop("judge")
            if "judge_error" in r:
                r["previous_judge_error"] = r.pop("judge_error")
            r["expected_status"] = cases[r["id"]].get("expected_status","answerable")
            r["category"] = cases[r["id"]].get("category")
        write_json(args.output, output)
    primary, verifier = models(args)
    try:
        for i,row in enumerate(output["rows"],1):
            if "judge" in row or "judge_error" in row:
                continue
            if "result" not in row or "error" in row:
                row["judge_error"] = "No completed archived answer"
            else:
                try:
                    row["judge"] = evaluate(cases[row["id"]], row["result"], atoms[row["id"]], primary, verifier)
                except Exception as exc:
                    row["judge_error"] = f"{type(exc).__name__}: {exc}"
            print(f"{i}/{len(output['rows'])} {row['id']} {row.get('judge',{}).get('status','needs_review')}", flush=True)
            write_json(args.output, output)
        s = summary(output["rows"])
        output["summary"]["evaluation"] = s
        output["summary"]["evaluation_by_category"] = breakdown(output["rows"])
        if args.reference_review:
            output["reference_review_comparison"] = compare_review(output["rows"], args.reference_review, meta)
        output["v4_complete"] = True
        write_json(args.output, output)
        print(json.dumps(s, ensure_ascii=False, indent=2))
        if args.reference_review:
            print("Reference review disagreements:", len(output["reference_review_comparison"]["disagreements"]))
    finally:
        close_models(primary, verifier)


if __name__ == "__main__":
    main()
