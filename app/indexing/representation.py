"""Lossless text windows and searchable semantic representations."""
import hashlib
from functools import lru_cache
@lru_cache(maxsize=1)
def tokenizer():
    import os
    # Loading a tokenizer can download its vocabulary; use bytes for offline operation.
    name=os.environ.get("LEGAL_GRAPHRAG_TOKENIZER","cl100k_base")
    if name=="bytes":return None
    try:
        import tiktoken
        return tiktoken.get_encoding(name)
    except Exception:
        return None

def token_count(text):
    t=tokenizer()
    # Conservative bound when tokenizer data is unavailable; never underbudget on byte-based models.
    return len(t.encode(text,disallowed_special=())) if t else len(text.encode("utf-8"))

def _largest_end(text,start,budget):
    lo=start+1; hi=len(text); best=start
    while lo<=hi:
        mid=(lo+hi)//2
        if token_count(text[start:mid])<=budget:
            best=mid;lo=mid+1
        else: hi=mid-1
    return max(start+1,best)

def windows(text,budget,overlap):
    """Exact character offsets, no token decoding/reconstruction."""
    start=0
    while start<len(text):
        end=_largest_end(text,start,budget)
        if end<len(text):
            cut=max(text.rfind("\n",start+1,end),text.rfind(" ",start+1,end))
            if cut>start+(end-start)//2: end=cut+1
        yield start,end,text[start:end]
        if end==len(text): break
        nxt=end
        if overlap:
            lo=start+1;hi=end
            while lo<=hi:
                mid=(lo+hi)//2
                if token_count(text[mid:end])<=overlap: nxt=mid;hi=mid-1
                else: lo=mid+1
        start=max(start+1,nxt)

def stable_id(*parts):
    import json
    return hashlib.sha256(json.dumps(parts,ensure_ascii=False,separators=(",",":"),default=str).encode()).hexdigest()

def describe_node(node,edges,nodes,budget,type_labels=()):
    # Base descriptors include multilingual labels and actual asserted facts, never original source text.
    base=" | ".join(dict.fromkeys([node.display,*node.labels,*node.descriptions]))
    if type_labels: base+="\nTypes: "+", ".join(type_labels)
    if node.legal_roles: base+="\nRoles: "+", ".join(sorted(node.legal_roles))
    facts=[f"{label}: {value}" for label,value in node.facts]
    for e in sorted(edges,key=lambda x:x.id):
        other=e.object if e.subject==node.uri else e.subject
        if "semantic" in e.roles and other in nodes and "semantic_entity" in nodes[other].roles:
            facts.append(e.text)
    facts=list(dict.fromkeys(facts))
    result=base[:budget]
    for fact in facts:
        if len(result)+len(fact)+1<=budget: result+="\n"+fact
    return result.strip() or node.display
