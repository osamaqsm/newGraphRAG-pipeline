"""Prepare ontology profile, graph validation and concept index."""
import argparse,json
from pathlib import Path
from app.config import Settings
from app.knowledge_graph.preparation import prepare_graph,open_index
from app.indexing.vector_store import OpenAIEmbedder

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--combined",type=Path);ap.add_argument("--ontology",type=Path);ap.add_argument("--abox",type=Path)
    ap.add_argument("--profile",type=Path);ap.add_argument("--inspect-only",action="store_true")
    ap.add_argument("--force-profile",action="store_true");ap.add_argument("--reset",action="store_true")
    args=ap.parse_args();s=Settings()
    updates={}
    if args.combined:updates["kg_ttl_path"]=args.combined
    if args.ontology or args.abox:
        if not args.ontology or not args.abox or args.combined:ap.error("Provide both --ontology and --abox, or --combined")
        updates.update({"kg_ttl_path":None,"ontology_path":args.ontology,"abox_path":args.abox})
    if args.profile:updates["profile_path"]=args.profile
    if args.force_profile and (args.profile or s.profile_path):ap.error("Force-profile requires no supplied PROFILE_PATH")
    s=s.model_copy(update=updates)
    store,report,root=prepare_graph(s,allow_profile_build=True,force_profile=args.force_profile)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.inspect_only:return
    if not report["usable"]:raise SystemExit("Graph has no reachable citable evidence; see validation report.")
    embedder=OpenAIEmbedder(s)
    try:
        index,_,identity=open_index(s,store,root,embedder,prepare=True,reset=args.reset)
        index.close()
        print(json.dumps({"status":"ready","fingerprint":store.profile.fingerprint,"index_id":identity,"embedding_input_tokens":embedder.tokens},indent=2))
    finally:embedder.close()
if __name__=="__main__":main()
