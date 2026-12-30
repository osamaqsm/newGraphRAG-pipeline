"""Compare single-call judge with frozen calibration answers; split names retained for reproducibility."""
import argparse,json
from pathlib import Path
from app.config import Settings
from evaluation.reference_provider import ReferenceProvider
from evaluation.reference_judge import evaluate, METRICS, VERSION, digest, validate_gold
from evaluation.rejudge_v4 import write_json

def compare(case, judged):
    if judged["status"]!="judged":return ["needs_review"]
    diffs=[k for k in METRICS if judged[k]!=case["expected"][k]]
    states={f["id"]:f["state"] for f in judged["facts"]}
    if states!=case["expected_states"]:diffs.append("criteria")
    return diffs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,required=True);p.add_argument("--split",choices=["dev","test","all"],required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--judge-provider",default="openai");p.add_argument("--judge-model",required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.resolve()==a.cases.resolve():p.error("Use a new output file")
    raw=a.cases.read_bytes();data=json.loads(raw);all_cases=data["cases"]
    cases=[c for c in all_cases if a.split=="all" or c["split"]==a.split]
    if not cases or len({c["id"] for c in all_cases})!=len(all_cases):p.error("Invalid calibration cases")
    if {c["gold"]["id"] for c in all_cases if c["split"]=="dev"} & {c["gold"]["id"] for c in all_cases if c["split"]=="test"}:p.error("Question leakage between splits")
    for c in cases:validate_gold(c["gold"])
    out={"version":VERSION,"split":a.split,"cases_sha256":digest(raw),"review_status":data["review_status"],"judge_provider":a.judge_provider,"judge_model":a.judge_model,"complete":False,"rows":[]}
    judge=ReferenceProvider(Settings(),a.judge_provider,a.judge_model)
    try:
        for c in cases:
            g=c["gold"];j=evaluate(g,c["result"],g,judge)
            diffs=compare(c,j)
            out["rows"].append({"id":c["id"],"split":c["split"],"question":g["question"],"answer":c["result"]["answer"],"note":c["note"],"expected":c["expected"],"expected_states":c["expected_states"],"judge":j,"disagreements":diffs})
            write_json(a.output,out);print(f"{len(out['rows'])}/{len(cases)} {c['id']} {'MATCH' if not diffs else ', '.join(diffs)}",flush=True)
        rows=out["rows"]
        agreement={}
        for k in METRICS:
            eligible=[r for r in rows if r["expected"][k] is not None or k=="faithfulness"]
            agreement[k]=sum(r["judge"]["status"]=="judged" and r["judge"][k]==r["expected"][k] for r in eligible)/len(eligible) if eligible else None
        out["summary"]={"cases":len(rows),"exact_agreement":sum(not r["disagreements"] for r in rows)/len(rows),"needs_review":sum(r["judge"]["status"]!="judged" for r in rows),"metric_agreement":agreement}
        if a.split=="all":
            out["summary_by_split"]={}
            for split in ("dev","test"):
                subset=[r for r in rows if r["split"]==split]
                metric_agreement={}
                for k in METRICS:
                    eligible=[r for r in subset if r["expected"][k] is not None or k=="faithfulness"]
                    metric_agreement[k]=sum(r["judge"]["status"]=="judged" and r["judge"][k]==r["expected"][k] for r in eligible)/len(eligible) if eligible else None
                out["summary_by_split"][split]={"cases":len(subset),"exact_agreement":sum(not r["disagreements"] for r in subset)/len(subset) if subset else None,"needs_review":sum(r["judge"]["status"]!="judged" for r in subset),"metric_agreement":metric_agreement}
        out["complete"]=True;write_json(a.output,out);print(json.dumps(out["summary"],indent=2))
        if a.split=="all":print(json.dumps(out["summary_by_split"],indent=2))
    finally:judge.close()
if __name__=="__main__":main()
