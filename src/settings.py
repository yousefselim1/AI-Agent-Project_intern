# src/settings.py
import os, requests

# === API keys / models ===
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY")

GENERATOR_MODEL_PRIMARY  = os.getenv("GENERATOR_MODEL_PRIMARY",  "gemini-2.0-flash")
GENERATOR_MODEL_FALLBACK = os.getenv("GENERATOR_MODEL_FALLBACK", "gemini-1.5-flash")
EVALUATOR_MODEL          = os.getenv("EVALUATOR_MODEL",          "gemini-1.5-flash")

# === Retrieval / chunking ===
EMBEDDING_MODEL   = "intfloat/e5-large"
NLI_MODEL         = "microsoft/deberta-v3-large-mnli"
CHUNK_SIZE_WORDS  = 400
FAISS_K           = 3

# === LLM temperatures / loops ===
LLM_TEMPERATURE_PLAN = 0.0
LLM_TEMPERATURE_GEN  = 0.4
LLM_TEMPERATURE_EVAL = 0.0
MAX_JSON_RETRY       = 2

# === Evaluator batching ===
EVAL_BATCH_SIZE = int(os.getenv("EVAL_BATCH_SIZE", "8"))
# === Output ===
OUTPUT_DIR = "./outputs"

# HTTP timeouts
REQUEST_TIMEOUT_SECS = int(os.getenv("REQUEST_TIMEOUT_SECS", "65"))

class GeminiClient:
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    def chat_completion(self, messages, temperature=0.0, max_output_tokens=1024):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}
        prompt = "\n".join([m["content"] for m in messages if m["role"] == "user"])
        data = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": float(temperature),
                "maxOutputTokens": int(max_output_tokens),
            },
        }
        resp = requests.post(url, headers=headers, json=data, timeout=REQUEST_TIMEOUT_SECS)
        resp.raise_for_status()
        return resp.json()

def build_gemini_client(model_name: str) -> GeminiClient:
    return GeminiClient(GEMINI_API_KEY, model_name)

def get_model_clients():
    """Returns ((gen_client, gen_model_name), (eval_client, eval_model_name))."""
    gen_primary = build_gemini_client(GENERATOR_MODEL_PRIMARY)
    eval_client = build_gemini_client(EVALUATOR_MODEL)
    return ((gen_primary, GENERATOR_MODEL_PRIMARY), (eval_client, EVALUATOR_MODEL))

# Convenience helpers to avoid tuple misuse
def get_generation_client() -> GeminiClient:
    (client, _), _ = get_model_clients()
    return client

def get_evaluator_client() -> GeminiClient:
    _, (client, _) = get_model_clients()
    return client

# Back-compat for any old imports
def get_model_client():
    return get_generation_client(), GENERATOR_MODEL_PRIMARY
