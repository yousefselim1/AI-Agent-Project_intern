# src/planner.py
import json, re, random, time, requests
from typing import Dict, Any, List, Tuple
from src.settings import get_model_clients, LLM_TEMPERATURE_PLAN

# Use the generator-side client for planning
(gen_client, PLAN_NAME), _ = get_model_clients()

RETRYABLE_STATUS = {429, 500, 502, 503, 504}

def _call_with_retries(prompt: str, temp: float, max_tokens: int = 768,
                       max_retries: int = 5, base_sleep: float = 1.5) -> str:
    """
    Robust LM call with backoff for transient 5xx/429 errors.
    """
    last_err = None
    for attempt in range(max_retries):
        try:
            res = gen_client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                max_output_tokens=max_tokens,
            )
            return res["candidates"][0]["content"]["parts"][0]["text"]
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
    if last_err:
        raise last_err

def _clean_json_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text)
    text = re.sub(r"```$", "", text)
    return text.strip()

def _safe_json_parse(text: str):
    """
    Be liberal in what we accept: try direct JSON first, then extract the
    first [...] block (handles extra prose / cutoffs).
    """
    t = _clean_json_text(text)
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r'(\[[\s\S]*\])', t)
        if m:
            try:
                return json.loads(_clean_json_text(m.group(1)))
            except Exception:
                return []
        return []

def _first_int_in(s: str, default: int = 10) -> int:
    m = re.search(r'(\d+)', s)
    if not m:
        return default
    try:
        return max(1, int(m.group(1)))
    except Exception:
        return default

def _normalize_distribution(count_total: int, dist: Dict[str, int] | None) -> Dict[str, int]:
    """
    Ensure keys exist and sum equals count_total (easy/medium/hard).
    """
    if not isinstance(dist, dict):
        dist = {}
    e = int(dist.get("easy", 0))
    m = int(dist.get("medium", 0))
    h = int(dist.get("hard", 0))
    s = e + m + h
    if s <= 0:
        # default split 40/40/20 rounded
        e = int(round(count_total * 0.4))
        m = int(round(count_total * 0.4))
        h = max(0, count_total - (e + m))
    elif s != count_total:
        # scale proportionally
        def scale(v): 
            return int(round(v * (count_total / s)))
        e, m, h = scale(e), scale(m), scale(h)
        # fix rounding drift
        drift = count_total - (e + m + h)
        # add drift to the largest bucket
        trip = [("easy", e), ("medium", m), ("hard", h)]
        trip.sort(key=lambda x: x[1], reverse=True)
        if drift != 0:
            name, val = trip[0]
            if name == "easy": e += drift
            elif name == "medium": m += drift
            else: h += drift
    return {"easy": e, "medium": m, "hard": h}

def _fallback_objectives(teacher_request: str, count_total: int) -> List[Dict[str, Any]]:
    """
    When parsing fails, produce one solid objective based on the request.
    """
    desc = re.sub(r"\s+", " ", teacher_request).strip()
    if not desc:
        desc = "Create questions aligned to the uploaded material."
    dist = _normalize_distribution(count_total, None)
    return [{
        "id": "1",
        "description": desc,
        "blooms_level": "Apply",
        "skill": "Mixed",
        "count_total": count_total,
        "distribution": dist
    }]

def _build_prompt(chunks: List[str], teacher_request: str, q_type: str, count_default: int) -> str:
    """
    Keep the prompt short to avoid token cutoffs, but very explicit about JSON-only.
    """
    # Use a tiny slice of content just to anchor the topic
    context_preview = "\n\n".join(chunks[:2]) if chunks else ""
    return f"""
You are a planning assistant for an English teacher.

Teacher request (may be Arabic or any language):
\"\"\"{teacher_request.strip()}\"\"\"

Question type required: {q_type}

Source context (preview):
\"\"\"{context_preview[:1800]}\"\"\"

TASK:
Return a JSON array of 1–5 planning objectives. Each element MUST be an object with EXACTLY these keys:
- "id": short string like "4.1"
- "description": one-sentence objective, specific and actionable
- "blooms_level": one of ["Remember","Understand","Apply","Analyze","Evaluate","Create"]
- "skill": one of ["Grammar","Reading","Writing","Vocab","Listening","Speaking","CriticalThinking","Mixed"]
- "count_total": integer (number of items to generate for this objective). If the teacher mentions a number, use it; otherwise use {count_default}.
- "distribution": object with integer keys "easy","medium","hard" that sum to count_total

OUTPUT RULES:
- Output ONLY valid JSON. No prose, no code fences.
- Keep total tokens small; keep descriptions concise.
"""

def plan(ingest_out: Dict[str, Any], **context) -> Dict[str, Any]:
    teacher_request = (context.get("teacher_request") or "").strip()
    q_type = (context.get("q_type") or "MCQ").strip()

    chunks: List[str] = ingest_out.get("chunks", [])
    # If the teacher hinted a number, prefer it (e.g., "10")
    default_count = _first_int_in(teacher_request, default=10)

    prompt = _build_prompt(chunks, teacher_request, q_type, default_count)
    raw = _call_with_retries(prompt, temp=LLM_TEMPERATURE_PLAN, max_tokens=768)

    parsed = _safe_json_parse(raw)
    if not isinstance(parsed, list) or not parsed:
        # Fall back rather than raising
        objectives = _fallback_objectives(teacher_request, default_count)
    else:
        # Clean/normalize each objective
        objectives = []
        for i, obj in enumerate(parsed, 1):
            if not isinstance(obj, dict):
                continue
            ct = int(obj.get("count_total", default_count))
            dist = _normalize_distribution(ct, obj.get("distribution"))
            description = str(obj.get("description", teacher_request or "Objective")).strip()
            if not description:
                description = "Objective"
            objectives.append({
                "id": str(obj.get("id", str(i))),
                "description": description,
                "blooms_level": str(obj.get("blooms_level", "Apply")),
                "skill": str(obj.get("skill", "Mixed")),
                "count_total": ct,
                "distribution": dist
            })
        if not objectives:
            objectives = _fallback_objectives(teacher_request, default_count)

    return {
        "ingest": {"chunks": chunks},
        "objectives": objectives,
        "teacher_request": teacher_request,
        "q_type": q_type,
        "model": PLAN_NAME,
        "raw_plan_text": raw  # useful for debugging if needed
    }
