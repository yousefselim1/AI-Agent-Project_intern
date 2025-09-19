# src/evaluator.py
import json, re, random, time, requests
from typing import Any, List, Dict

from src.settings import get_model_clients, LLM_TEMPERATURE_EVAL
# Be tolerant if settings doesn't export EVAL_BATCH_SIZE yet
try:
    from src.settings import EVAL_BATCH_SIZE
except Exception:
    EVAL_BATCH_SIZE = 8

# Use the evaluator client (second tuple)
_, (eval_client, EVAL_NAME) = get_model_clients()

RETRYABLE = {429, 500, 502, 503, 504}

def call_lm(prompt: str, temp: float = LLM_TEMPERATURE_EVAL,
            max_retries: int = 6, base_wait: float = 2.0) -> str:
    """
    Calls the evaluator model with bounded retries and exponential backoff.
    """
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            res = eval_client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
            )
            return res["candidates"][0]["content"]["parts"][0]["text"]
        except requests.exceptions.HTTPError as e:
            code = getattr(e.response, "status_code", None)
            if code in RETRYABLE:
                # Respect Retry-After if provided
                ra = e.response.headers.get("Retry-After") if e.response else None
                wait = float(ra) if (ra and ra.isdigit()) else min(90, (base_wait * (2 ** attempt)) + random.uniform(0, 1.5))
                print(f"[EVAL retry] {code}; sleeping {wait:.1f}s")
                time.sleep(wait)
                last_err = e
                continue
            last_err = e
            break
        except Exception as e:
            wait = min(45, (base_wait * (2 ** attempt)) + random.uniform(0, 1.5))
            print(f"[EVAL transient error] {e}; sleeping {wait:.1f}s")
            time.sleep(wait)
            last_err = e
    if last_err:
        raise RuntimeError("Max retries exceeded due to errors") from last_err
    raise RuntimeError("Max retries exceeded due to errors")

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

def _make_eval_prompt(items_json: list, objective: dict) -> str:
    """
    Multilingual (English/Arabic) evaluator prompt. It validates structure and
    alignment with the teacher objective.
    """
    return f"""
You are an automated item quality checker for teachers. The content can be in English or Arabic.
IMPORTANT: Return ONLY a valid JSON array. No prose.

Language behavior:
- If the objective text looks Arabic, write your notes in Arabic. Otherwise, write notes in English.

Teacher objective (follow strictly):
{json.dumps(objective, ensure_ascii=False, indent=2)}

Items to evaluate (array):
{json.dumps(items_json, ensure_ascii=False, indent=2)}

For EACH item, output an object with:
- "id": index of the item in the input list (0-based)
- "clarity": {"{"}"pass|fail{"}"} and "notes"
- "alignment_with_objective": {"{"}"pass|fail{"}"} and "notes"
- "grammar_ok": {"{"}"pass|fail{"}"} and "notes"
- "structure_ok": {"{"}"pass|fail{"}"} and "notes"  # e.g., MCQ has options (4–5), TF uses True/False, ShortAnswer has no options
- "suggested_fix": text with a minimal edit if needed ("" if none)
- "predicted_difficulty": one of "easy" | "medium" | "hard"

Validation guidance:
- REQUIRED keys per item:
  * "question" must be non-empty.
  * MCQ/TF items: must have "options" array; TF options should be ["True","False"] (case-insensitive ok).
  * Short-answer items must NOT include options and should include "answer" or "expected_answer".
  * "correct_answer" (MCQ/TF) must exactly match one of the options.
- Reject or fail items that hallucinate content not grounded in the context/objective.

Return ONLY a JSON array.
"""

def evaluate_items(items_json: list, objective: dict) -> list:
    prompt = _make_eval_prompt(items_json, objective)
    out = call_lm(prompt, temp=LLM_TEMPERATURE_EVAL)
    evals = _safe_json_parse(out)
    if not isinstance(evals, list):
        evals = [{"raw_output": out}]
    return evals

def evaluate(gen_out: Dict[str, Any], **context) -> Dict[str, Any]:
    """
    Evaluates generated items per objective. Supports batching via EVAL_BATCH_SIZE
    to keep prompts reasonably sized.
    """
    results = []
    for bundle in gen_out.get("items_by_objective", []):
        obj = bundle["objective"]
        items = bundle["items"]

        # Batch if many items
        all_evals: list = []
        if not isinstance(items, list): items = []
        for i in range(0, len(items), EVAL_BATCH_SIZE):
            chunk = items[i:i + EVAL_BATCH_SIZE]
            ev = evaluate_items(chunk, obj)
            all_evals.extend(ev if isinstance(ev, list) else [ev])

        results.append({"objective": obj, "evaluations": all_evals})

    flat_evals = [e for b in results for e in b["evaluations"]]
    return {"by_objective": results, "evaluations": flat_evals, "generated": gen_out}
