# src/generator.py
import json, re, time, random, requests
from src.settings import (
    get_model_clients, build_gemini_client,
    GENERATOR_MODEL_FALLBACK, LLM_TEMPERATURE_GEN
)
from .embeddings_index import EmbeddingIndex

(gen_client, GEN_NAME), _ = get_model_clients()
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

def _call_with_retries(client, prompt, temp, max_tokens=1024, max_retries=5, base_sleep=1.5):
    last_err = None
    for attempt in range(max_retries):
        try:
            return client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                max_output_tokens=max_tokens,
            )
        except requests.exceptions.HTTPError as e:
            status = getattr(e.response, "status_code", None)
            last_err = e
            if status in RETRYABLE_STATUS:
                sleep = min(32, base_sleep * (2 ** attempt)) + random.uniform(0, 0.6)
                time.sleep(sleep); continue
            raise
        except Exception as e:
            last_err = e
            sleep = min(16, base_sleep * (2 ** attempt)) + random.uniform(0, 0.6)
            time.sleep(sleep); continue
    if last_err: raise last_err

def _clean_json_text(text: str) -> str:
    text = re.sub(r"^```(json)?", "", text.strip())
    text = re.sub(r"```$", "", text.strip())
    return text

def _safe_json_parse(text: str):
    text = _clean_json_text(text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r'(\[.*\])', text, re.S)
        if m:
            try:
                return json.loads(_clean_json_text(m.group(1)))
            except Exception:
                return []
        return []

def _call_lm(prompt, temp=LLM_TEMPERATURE_GEN):
    try:
        res = _call_with_retries(gen_client, prompt, temp, max_tokens=1024)
        return res["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as primary_err:
        try:
            fb_client = build_gemini_client(GENERATOR_MODEL_FALLBACK)
            res = _call_with_retries(fb_client, prompt, temp, max_tokens=1024, max_retries=5)
            return res["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            raise primary_err

def generate_items(context_text: str, objective: dict, q_type: str = "MCQ",
                   difficulty: str = "medium", count: int = 5):
    prompt = f"""
You are an expert English item writer for teachers.

Context (from textbook or reference material):
{context_text}

Instruction:
Generate {count} {q_type} questions matching the objective:
{json.dumps(objective, ensure_ascii=False, indent=2)}

STRICT FORMAT (each item MUST be an object with these keys):
- "question": a short question stem (always include this key)
- "options": an array of 4-5 options (for MCQ/TF only; TF options must be ["True","False"])
- "correct_answer": the exact correct option string (or exact short-answer string)
- "rationale": 1-2 sentences explaining the reasoning
- "estimated_difficulty": "easy" | "medium" | "hard"

Rules:
- Do NOT number the questions.
- The "question" field is REQUIRED. Do not leave it empty.
- Keep JSON valid; return ONLY a JSON array.
"""
    out = _call_lm(prompt)
    items = _safe_json_parse(out)
    if not isinstance(items, list): items = [{"raw_output": out}]
    for it in items:
        if isinstance(it, dict) and not it.get("question") and it.get("question_text"):
            it["question"] = it.get("question_text")
    return items

def generate(plan_out, **context):
    chunks = plan_out["ingest"]["chunks"]
    index = EmbeddingIndex(); index.build(chunks)

    q_type = context.get("q_type") or "MCQ"
    items_by_objective = []
    for obj in plan_out["objectives"]:
        desc = obj.get("description", "")
        total = int(obj.get("count_total", 5))
        dist = obj.get("distribution", {"easy": total//3, "medium": total//3, "hard": total - 2*(total//3)})

        retrieved = index.retrieve(desc, k=4)
        context_text = "\n\n".join([t for (t, _d) in retrieved]) if retrieved else "\n".join(chunks[:2])

        all_items = []
        for diff_label, ncount in dist.items():
            if ncount <= 0: continue
            batch = generate_items(context_text, obj, q_type=q_type, difficulty=diff_label, count=ncount)
            all_items.extend(batch if isinstance(batch, list) else [])
        items_by_objective.append({"objective": obj, "items": all_items})

    flat_items = [it for group in items_by_objective for it in group["items"]]
    return {"items_by_objective": items_by_objective, "items": flat_items, "plan": plan_out}


def clean_json_text(text: str) -> str:
    text = re.sub(r"^```(json)?", "", text.strip())
    text = re.sub(r"```$", "", text.strip())
    return text

def safe_json_parse(text: str):
    text = clean_json_text(text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r'(\[.*\])', text, re.S)
        if m:
            try:
                return json.loads(clean_json_text(m.group(1)))
            except Exception:
                return []
        return []

time.sleep(2)  # small pacing between calls

def _prompt_for(q_type: str, count: int, objective: dict, context_text: str) -> str:
    base = f"""
You are an expert English item writer for teachers.

Context (from textbook or reference material):
{context_text}

Objective (follow strictly):
{json.dumps(objective, ensure_ascii=False, indent=2)}

Generate {count} {q_type} items.
Each item MUST include:
- "question": the question stem (REQUIRED; if you also use "question_text", duplicate into "question")
- "rationale": 1–3 sentences
- "estimated_difficulty": "easy" | "medium" | "hard"
"""
    if q_type == "MCQ":
        base += """
- "options": 4–5 options
- "correct_answer": exactly one of the options (must match an option string)
"""
    elif q_type == "TF":
        base += """
- For True/False: you may omit "options" OR set options to ["True","False"]
- "correct_answer": "True" or "False"
"""
    else:  # ShortAnswer
        base += """
- Do NOT include options
- Include "answer" or "expected_answer" with the short answer
"""
    base += """
Rules:
- Do NOT number questions.
- Keep JSON valid; return ONLY a JSON array (no prose).
"""
    return base

# def generate_items(context_text: str, objective: dict, q_type: str = "MCQ",
#                    difficulty: str = "medium", count: int = 5):
#     prompt = _prompt_for(q_type, count, objective, context_text)
#     out = call_lm(prompt)
#     items = safe_json_parse(out)
#     if not isinstance(items, list):
#         items = [{"raw_output": out}]
#     # Normalize: ensure 'question' exists if 'question_text' was used
#     for it in items:
#         if isinstance(it, dict) and not it.get("question") and it.get("question_text"):
#             it["question"] = it["question_text"]
#     return items

# # --- Wrapper used by the blueprint ---
# from .embeddings_index import EmbeddingIndex

# def generate(plan_out, **context):
#     # Build retrieval index from ingest chunks
#     chunks = plan_out["ingest"]["chunks"]
#     index = EmbeddingIndex()
#     index.build(chunks)

#     q_type = (context.get("q_type") or "MCQ").strip()

#     items_by_objective = []
#     for obj in plan_out["objectives"]:
#         desc = obj.get("description", "")
#         total = int(obj.get("count_total", 5))
#         dist = obj.get("distribution", {"easy": total//3, "medium": total//3, "hard": total - 2*(total//3)})

#         # retrieve context per objective
#         retrieved = index.retrieve(desc, k=4)
#         context_text = "\n\n".join([t for (t, _d) in retrieved]) if retrieved else "\n".join(chunks[:2])

#         all_items = []
#         for diff_label, ncount in dist.items():
#             if ncount <= 0: continue
#             batch = generate_items(context_text, obj, q_type=q_type, difficulty=diff_label, count=ncount)
#             if isinstance(batch, list): all_items.extend(batch)
#         items_by_objective.append({"objective": obj, "items": all_items})

#     flat_items = [it for group in items_by_objective for it in group["items"]]
#     return {"items_by_objective": items_by_objective, "items": flat_items, "plan": plan_out}
