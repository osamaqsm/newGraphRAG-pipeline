"""Measure evaluator agreement on a small labelled challenge set; no GraphRAG calls."""
import argparse
import hashlib
import json
from pathlib import Path
from evaluation.judge_v4 import evaluate, VERSION
from evaluation.rejudge_v4 import add_model_args, models, close_models, write_json


def fixture_result(case):
    selected = []
    citations = []
    for i, window in enumerate(case["cited_windows"], 1):
        eid = f"fixture-{i}"
        selected.append({"evidence": {"id": eid, "source_uri": eid, "text": window}})
        citations.append({"citation": i, "evidence_id": eid, "source_uri": eid, "quotes": [window]})
    return {"answer": case["answer"], "retrieval": {"selected": selected}, "citations": citations}


def calibration_summary(rows):
    judged = [r for r in rows if r["judge"]["status"] == "judged"]
    matching = [r for r in judged if r["exact_match"]]
    tp = sum(r["expected"]["answer_accuracy"] and r["judge"]["answer_accuracy"] is True for r in rows)
    fp = sum(not r["expected"]["answer_accuracy"] and r["judge"]["answer_accuracy"] is True for r in rows)
    fn = sum(r["expected"]["answer_accuracy"] and r["judge"]["answer_accuracy"] is False for r in rows)
    tn = sum(not r["expected"]["answer_accuracy"] and r["judge"]["answer_accuracy"] is False for r in rows)
    skipped_positive = sum(r["expected"]["answer_accuracy"] and r["judge"]["status"] != "judged" for r in rows)
    def ratio(a,b):return a/b if b else None
    return {"cases":len(rows),"judged":len(judged),"needs_review":len(rows)-len(judged),
            "exact_case_agreement":ratio(len(matching),len(rows)),
            "answer_accuracy_agreement":ratio(tp+tn,len(rows)),
            "judge_precision":ratio(tp,tp+fp),"judge_recall":ratio(tp,tp+fn+skipped_positive),
            "false_positives":fp,"false_negatives":fn,
            "disagreements":[r["id"] for r in rows if not r["exact_match"]]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    add_model_args(p)
    args = p.parse_args()
    if args.output.exists() or args.cases.resolve()==args.output.resolve():
        p.error("Use a new output path.")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        p.error("Challenge set must contain unique cases.")
    primary, verifier = models(args)
    output = {"version":VERSION, "challenge_sha256":hashlib.sha256(args.cases.read_bytes()).hexdigest(),
              "judge_model":args.judge_model,"judge_provider":args.judge_provider,
              "verify_model":args.verify_model or args.judge_model,
              "verify_provider":args.verify_provider or args.judge_provider,"rows":[]}
    try:
        for i,c in enumerate(cases,1):
            # Expected metrics and labels are never sent to the evaluator.
            q = {k:c[k] for k in ("question","expected_status","reference_answer")}
            j = evaluate(q,fixture_result(c),c["atoms"],primary,verifier)
            exact = (j["status"]=="judged" and all(j[k]==v for k,v in c["expected"].items())
                     and {f["id"]:f["state"] for f in j["facts"]}==c["expected_states"])
            output["rows"].append({"id":c["id"],"judge":j,"expected":c["expected"],
                                   "expected_states":c["expected_states"],"exact_match":exact})
            output["summary"]=calibration_summary(output["rows"])
            print(f"{i}/{len(cases)} {c['id']} {'match' if exact else 'review'}",flush=True)
            write_json(args.output,output)
        print(json.dumps(output["summary"],ensure_ascii=False,indent=2))
    finally:
        close_models(primary,verifier)


if __name__ == "__main__":
    main()
