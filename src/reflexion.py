# src/reflexion.py
import json, re
from src.settings import get_model_clients

(gen_client, _), _ = get_model_clients()

def call_lm(prompt, temp=0.0):
    res = gen_client.chat_completion(messages=[{"role":"user","content":prompt}], temperature=temp)
    return res["candidates"][0]["content"]["parts"][0]["text"]

# analyze_and_suggest(...) unchanged (your version works fine)





def safe_json_loads(text: str):
    """
    Try to parse JSON safely. Cleans common LLM escape issues if needed.
    """
   
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract JSON object from text
        m = re.search(r'(\{.*\})', text, re.S)
        if m:
            candidate = m.group(1)
        else:
            candidate = text

        # Fix invalid backslashes (like "\something")
        clean = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', candidate)

        try:
            return json.loads(clean, strict=False)
        except Exception:
            return {"raw": text}


def analyze_and_suggest(items, evals):
    """
    Analyze generated items + evaluations, and suggest fixes.
    Returns dict with summary + actionable fixes.
    """
    prompt = f"""
You are a meta-analyst that receives:
- items: {json.dumps(items, ensure_ascii=False)}
- evaluations: {json.dumps(evals, ensure_ascii=False)}

Produce:
1) Short summary of main issues (top 5).
2) For each issue produce actionable fix instructions referencing item indexes.

Return JSON in the format:
{{
  "summary": "...",
  "fixes": [
    {{ "issue": "...", "instructions": "...", "items": [0, 2] }},
    ...
  ]
}}
"""

    out = call_lm(prompt)
    return safe_json_loads(out)



def reflect(eval_out, **context):
    # Build a single suggestions object over all items/evals
    gen = eval_out.get("generated", {})
    items = gen.get("items", [])
    evals = eval_out.get("evaluations", [])
    return analyze_and_suggest(items, evals)



