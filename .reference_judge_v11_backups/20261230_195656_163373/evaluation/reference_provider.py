"""Dedicated single-attempt OpenAI judge; production adapters are untouched."""
import json
from openai import OpenAI
from app.llm.structured_response import StructuredLLMResult, LLMUsage, _strict_schema

class ReferenceProvider:
    def __init__(self,settings,provider,model):
        if provider!="openai":raise ValueError("Reference judge v1 currently supports OpenAI only (one-request guarantee)")
        self.model=model
        self.client=OpenAI(api_key=settings.openai_api_key,timeout=settings.openai_timeout_seconds,max_retries=0)
    def generate_structured(self,*,instructions,payload,response_model,schema_name,max_output_tokens):
        r=self.client.responses.create(model=self.model,instructions=instructions,input=json.dumps(payload,ensure_ascii=False),store=False,max_output_tokens=max_output_tokens,text={"format":{"type":"json_schema","name":schema_name,"schema":_strict_schema(response_model.model_json_schema()),"strict":True}})
        if r.status!="completed" or not r.output_text:raise ValueError(f"Incomplete judge response: {r.status}")
        v=response_model.model_validate_json(r.output_text)
        u=LLMUsage(getattr(r.usage,"input_tokens",0) or 0,getattr(r.usage,"output_tokens",0) or 0)
        return StructuredLLMResult(v.model_dump(),u,"openai",self.model,r.output_text)
    def close(self):self.client.close()
