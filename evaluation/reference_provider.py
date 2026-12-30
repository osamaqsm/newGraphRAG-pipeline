"""Dedicated single-attempt OpenAI judge with inspectable raw failure output."""
import json
from openai import OpenAI
from app.llm.structured_response import StructuredLLMResult, LLMUsage, _strict_schema

class JudgeResponseError(ValueError):
    def __init__(self,message,raw_response,usage):
        super().__init__(message)
        self.raw_response=raw_response
        self.usage=usage

class ReferenceProvider:
    def __init__(self,settings,provider,model):
        if provider!="openai":raise ValueError("Reference judge currently supports OpenAI only (one-request guarantee)")
        self.model=model
        self.client=OpenAI(api_key=settings.openai_api_key,timeout=settings.openai_timeout_seconds,max_retries=0)
    def generate_structured(self,*,instructions,payload,response_model,schema_name,max_output_tokens):
        r=self.client.responses.create(model=self.model,instructions=instructions,input=json.dumps(payload,ensure_ascii=False),store=False,max_output_tokens=max_output_tokens,text={"format":{"type":"json_schema","name":schema_name,"schema":_strict_schema(response_model.model_json_schema()),"strict":True}})
        raw=getattr(r,"output_text","") or ""
        usage=getattr(r,"usage",None)
        u=LLMUsage(getattr(usage,"input_tokens",0) or 0,getattr(usage,"output_tokens",0) or 0)
        if r.status!="completed" or not raw:
            raise JudgeResponseError(f"Incomplete judge response: {r.status}",raw,u.to_dict())
        try:data=json.loads(raw)
        except (ValueError,TypeError) as exc:raise JudgeResponseError("Invalid judge JSON",raw,u.to_dict()) from exc
        # Evaluator validates schema and witnesses after preserving raw output.
        return StructuredLLMResult(data,u,"openai",self.model,raw)
    def close(self):self.client.close()
