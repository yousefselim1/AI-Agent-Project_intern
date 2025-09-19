from __future__ import annotations
import json, time, uuid, threading, re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional, List
from flask import Blueprint, current_app, jsonify, request, send_file, render_template_string
from werkzeug.utils import secure_filename

# pipeline pieces
from src.ingest import ingest_pdf
from src.planner import plan
from src.generator import generate
from src.evaluator import evaluate
from src.reflexion import reflect
from src.packager import package

workflow = Blueprint("workflow", __name__, url_prefix="/workflow")

DEFAULTS = {
    "WORK_DIR": "./work",
    "STEP_WAIT_SECONDS": 2.0,
    "API_BASE_URL": None,
    "API_KEY": None,
    "MAX_REFINEMENT_LOOPS": 2,  # auto-refinement passes
}
ALLOWED_EXTENSIONS = {"pdf"}

@dataclass
class RunState:
    run_id: str
    status: str            # created|running|failed|completed
    step: str
    error: Optional[str] = None
    artifact_path: Optional[str] = None  # teacher file (docx)
    meta: Dict[str, Any] = None          # misc: paths, request, q_type, quiz url, student_title
    message: Optional[str] = None
    heartbeat_ts: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

def _cfg(k: str): 
    return current_app.config.get(k, DEFAULTS.get(k))

def _work_dirs():
    base = Path(_cfg("WORK_DIR"))
    d = {
        "base": base,
        "uploads": base / "uploads",
        "runs": base / "runs",
        "outputs": base / "outputs",
        "tmp": base / "tmp",
    }
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d

def _run_file(run_id: str) -> Path:
    return _work_dirs()["runs"] / f"{run_id}.json"

def _save_state(s: RunState):
    _run_file(s.run_id).write_text(s.to_json(), encoding="utf-8")

def _load_state(run_id: str) -> RunState:
    return RunState(**json.loads(_run_file(run_id).read_text(encoding="utf-8")))

def _step_wait():
    time.sleep(float(_cfg("STEP_WAIT_SECONDS")))

def _allowed(fn: str) -> bool:
    return "." in fn and fn.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def _heartbeat(state: RunState, msg: str):
    state.message = msg
    state.heartbeat_ts = time.time()
    _save_state(state)

def _context(extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    w = _work_dirs()
    ctx = {
        "api_base_url": _cfg("API_BASE_URL"),
        "api_key": _cfg("API_KEY"),
        "work_dir": str(w["base"]),
        "outputs_dir": str(w["outputs"]),
        "tmp_dir": str(w["tmp"]),
    }
    if extra:
        ctx.update(extra)
    return ctx

# ----------------------------- Teacher UI -----------------------------
@workflow.route("/ui", methods=["GET"])
def ui():
    return render_template_string("""<!doctype html><html><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>English Agent – PDF Workflow</title>
<style>
  :root{--bg:#f7fafc;--card:#fff;--text:#1a202c;--muted:#4a5568;--accent:#3b82f6;--ok:#16a34a;--err:#ef4444}
  body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial;background:var(--bg);color:var(--text)}
  .wrap{max-width:960px;margin:40px auto;padding:0 16px}
  .card{background:var(--card);border-radius:16px;box-shadow:0 8px 24px rgba(0,0,0,.06);padding:24px}
  h1{margin:0 0 8px;font-size:28px}.sub{color:var(--muted);margin-bottom:18px}
  .row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end}
  label{font-size:12px;color:#475569;margin-bottom:4px;display:block}
  .col{display:flex;flex-direction:column;gap:6px}
  input[type=file], input[type=text], select{padding:10px 12px;border:1px solid #e5e7eb;border-radius:10px;background:#fff;min-width:240px}
  button{border:0;border-radius:12px;padding:12px 16px;font-weight:600;cursor:pointer;background:var(--accent);color:#fff}
  button:disabled{opacity:.6;cursor:not-allowed}
  .status{margin-top:18px;padding:12px;border-radius:12px;background:#f1f5f9;color:#0f172a;white-space:pre-wrap}
  .mono{font-family:ui-monospace,Menlo,Consolas,monospace}
  .ok{color:var(--ok);font-weight:700}.err{color:var(--err);font-weight:700}
  .progress{height:8px;border-radius:999px;background:#e5e7eb;overflow:hidden;margin-top:12px}
  .bar{height:8px;width:0;background:var(--accent);transition:width .35s}
  a.btn{display:inline-block;margin-top:12px;text-decoration:none;background:var(--ok);color:#fff;padding:10px 14px;border-radius:12px}
  .chat{margin-top:18px;border:1px solid #e5e7eb;border-radius:16px;background:#fff}
  .chatHead{padding:12px 16px;border-bottom:1px solid #e5e7eb;font-weight:700}
  .chatBody{max-height:220px;overflow:auto;padding:12px 16px}
  .bubble{margin:8px 0;padding:10px 12px;border-radius:12px;display:inline-block}
  .me{background:#e0f2fe}.sys{background:#f8fafc}
  .chatFoot{display:flex;gap:8px;padding:12px 16px;border-top:1px solid #e5e7eb}
  .chatFoot input{flex:1;padding:10px 12px;border:1px solid #e5e7eb;border-radius:10px}
  .links{display:flex;gap:12px;margin-top:12px;flex-wrap:wrap}
  .pill{background:#e2e8f0;border-radius:999px;padding:8px 12px}
</style></head><body>
<div class="wrap"><div class="card">
  <h1>Upload a PDF</h1>

  <form id="uploadForm" class="row">
    <div class="col">
      <label for="pdf">PDF file</label>
      <input id="pdf" name="file" type="file" accept="application/pdf" required />
    </div>
    <div class="col">
      <label for="q_type">Question type</label>
      <select id="q_type" name="q_type">
        <option value="MCQ" selected>MCQ (Multiple Choice)</option>
        <option value="TF">True / False</option>
        <option value="ShortAnswer">Short Answer</option>
      </select>
    </div>
    <!-- NEW: student-visible title -->
    <div class="col">
      <label for="student_title">Quiz title (student view)</label>
      <input id="student_title" name="student_title" type="text"
             placeholder="English Quiz" value="English Quiz" />
    </div>
    <div class="col" style="gap:0">
      <button id="submitBtn" type="submit" style="margin-top:22px">Start</button>
    </div>
    <input type="hidden" id="teacher_request" name="teacher_request" />
  </form>

  <div class="chat">
    <div class="chatHead">what to do for you today</div>
    <div id="chatBody" class="chatBody">
      <div class="bubble sys">Example: “Create 20 MCQs from Unit 4 (Passive Voice): Grammar 60%, Reading 40%. Difficulty: 40% easy, 40% medium, 20% hard. Bloom’s: Understand, Apply, Analyze.”</div>
    </div>
    <div class="chatFoot">
      <input id="msg" type="text" placeholder="Type your instruction and press Add…" />
      <button id="addMsg" type="button">Add</button>
      <button id="clearMsg" type="button">Clear</button>
    </div>
  </div>

  <div id="status" class="status" style="display:none"></div>
  <div class="progress"><div id="bar" class="bar"></div></div>
  <div class="links" id="links" style="display:none">
    <a id="dl" class="btn" href="#" download>Download (DOCX)</a>
    <a id="openQuiz" class="btn" href="#" target="_blank" rel="noopener">Open Quiz</a>
    <span id="quizLink" class="pill"></span>
  </div>

  <p class="sub">Tip: the server waits briefly between steps to respect API pacing.</p>
</div></div>

<script>
const statusBox=document.getElementById('status'),bar=document.getElementById('bar'),btn=document.getElementById('submitBtn'),form=document.getElementById('uploadForm');
const links=document.getElementById('links'), dl=document.getElementById('dl'), quizLinkSpan=document.getElementById('quizLink'), openQuiz=document.getElementById('openQuiz');
const teacherRequest=document.getElementById('teacher_request');
const chatBody=document.getElementById('chatBody'); const msg=document.getElementById('msg'); const addMsg=document.getElementById('addMsg'); const clearMsg=document.getElementById('clearMsg');

let transcript=[];
function addBubble(text, who){ const d=document.createElement('div'); d.className='bubble '+(who||'me'); d.textContent=text; chatBody.appendChild(d); chatBody.scrollTop=chatBody.scrollHeight; }
addMsg.onclick=()=>{ if(!msg.value.trim()) return; transcript.push(msg.value.trim()); addBubble(msg.value.trim(),'me'); msg.value=''; syncHidden(); }
clearMsg.onclick=()=>{ transcript=[]; chatBody.innerHTML=''; syncHidden(); }
function syncHidden(){ teacherRequest.value = transcript.join("\\n"); }

const steps=["ingest","plan","generate","evaluate","reflect","package"];
function stepIndex(s){const i=steps.indexOf(s);return i<0?0:i+1}
function setProgress(s){const pct=Math.min(100,Math.round((stepIndex(s)/steps.length)*100)); bar.style.width=pct+"%";}

async function poll(runId){
  while(true){
    const r=await fetch(`/workflow/status/${runId}`); const data=await r.json();
    statusBox.style.display='block'; setProgress(data.step);
    const msg = data.message ? ` • ${data.message}` : '';
    if(data.status==='completed'){
      statusBox.innerHTML=`<span class="ok">Completed.</span> Step: <b>${data.step}</b>${msg}`;
      links.style.display='flex';
      dl.href = `/workflow/result/${runId}`;
      const qp = (data.meta && data.meta.quiz_path) ? data.meta.quiz_path : `/workflow/quiz/${runId}`;
      const quizUrl = `${location.origin}${qp}`;
      openQuiz.href = quizUrl;
      quizLinkSpan.textContent = `Share this quiz: ${quizUrl}`;
      btn.disabled=false; break;
    }
    if(data.status==='failed'){
      statusBox.innerHTML=`<span class="err">Failed.</span> Step: <b>${data.step}</b>\\n${data.error||''}`; btn.disabled=false; break;
    }
    statusBox.innerHTML=`Status: <b>${data.status}</b> • Step: <b>${data.step}</b>${msg} • Run: ${data.run_id}`;
    await new Promise(res=>setTimeout(res,1200));
  }
}

form.addEventListener('submit', async (e)=>{
  e.preventDefault();
  if(transcript.length===0 && !teacherRequest.value){ addBubble('Tip: add at least one instruction above.','sys'); return; }
  btn.disabled=true; statusBox.style.display='block'; statusBox.textContent='Uploading…'; links.style.display='none'; setProgress('ingest');

  const fd=new FormData(form);
  try{
    const resp=await fetch('/workflow/upload',{method:'POST',body:fd});
    const data=await resp.json();
    if(!resp.ok){ statusBox.innerHTML=`<span class="err">Upload failed</span>\\n${(data&&data.error)||resp.statusText}`; btn.disabled=false; return; }
    statusBox.innerHTML=`Started. Run ID: ${data.run_id}`; poll(data.run_id);
  }catch(err){ statusBox.innerHTML=`<span class="err">Network error:</span> ${err}`; btn.disabled=false; }
});
</script>
</body></html>""")

# ------------------------ background pipeline with refinement ------------------------
def _run_pipeline(app, run_id: str, pdf_path: Path, teacher_request: str, q_type: str):
    with app.app_context():
        state = _load_state(run_id)
        try:
            # carry student_title from meta (default safe title)
            student_title = ((state.meta or {}).get("student_title") or "English Quiz").strip() or "English Quiz"

            ctx = _context({"teacher_request": teacher_request, "q_type": q_type})

            # Ingest
            state.status, state.step = "running", "ingest"
            _heartbeat(state, "Loading PDF & chunking…")
            ingest_out = ingest_pdf(pdf_path, **ctx)
            _step_wait()

            # Plan
            state.step = "plan"
            _heartbeat(state, "Planning objectives…")
            plan_out = plan(ingest_out, **ctx)
            _step_wait()

            # Refinement loop
            max_loops = int(_cfg("MAX_REFINEMENT_LOOPS") or 1)
            refinement_feedback = None
            final_gen = None
            final_eval = None

            for loop_idx in range(max_loops):
                loop_note = f"(pass {loop_idx+1}/{max_loops})"

                state.step = "generate"
                _heartbeat(state, f"Generating items {loop_note} ({q_type})…")
                gen_out = generate({**plan_out}, **{**ctx, "refinement_feedback": refinement_feedback})
                _step_wait()

                state.step = "evaluate"
                _heartbeat(state, f"Evaluating items {loop_note}…")
                eval_out = evaluate(gen_out, **ctx)
                _step_wait()

                state.step = "reflect"
                _heartbeat(state, f"Reflecting & collecting fixes {loop_note}…")
                reflect_out = reflect(eval_out, **ctx)
                _step_wait()

                fixes = (reflect_out or {}).get("fixes") or []
                has_actionable = isinstance(fixes, list) and len(fixes) > 0
                if has_actionable and (loop_idx + 1) < max_loops:
                    refinement_feedback = reflect_out
                    continue

                final_gen, final_eval = gen_out, eval_out
                break

            # Persist items (server-side copy incl. answers) for the quiz routes
            runs_dir = _work_dirs()["runs"]
            items_path = runs_dir / f"{run_id}-items.json"
            items_to_write = (final_gen.get("items", []) if final_gen else [])
            items_path.write_text(
                json.dumps(items_to_write, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            # Package teacher artifact (DOCX)
            state.step = "package"
            _heartbeat(state, "Packaging outputs…")
            artifact_path = package(final_gen, final_eval, **ctx)
            state.artifact_path = str(artifact_path)

            # Save relative quiz path; UI builds absolute URL
            quiz_path = f"/workflow/quiz/{run_id}"
            meta = state.meta or {}
            meta.update({
                "items_path": str(items_path),
                "docx_path": str(artifact_path),
                "quiz_path": quiz_path,
                "student_title": student_title,  # keep what teacher chose
            })
            state.meta = meta

            _heartbeat(state, f"Share quiz: {quiz_path}")

            state.status, state.step = "completed", "done"
            _save_state(state)

        except Exception as e:
            state.status, state.error = "failed", f"{type(e).__name__}: {e}"
            _save_state(state)

# ----------------------------- API: start & status & download -----------------------------
@workflow.route("/upload", methods=["POST"])
def upload_and_run():
    if "file" not in request.files:
        return jsonify({"error": "Missing file part (use field name 'file')"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    if not _allowed(f.filename):
        return jsonify({"error": "Only PDF files are allowed"}), 400

    teacher_request = request.form.get("teacher_request", "").strip()
    q_type = (request.form.get("q_type") or "MCQ").strip()
    student_title = (request.form.get("student_title") or "English Quiz").strip() or "English Quiz"

    dirs = _work_dirs()
    pdf_path = dirs["uploads"] / secure_filename(f.filename)
    f.save(str(pdf_path))

    run_id = uuid.uuid4().hex
    state = RunState(
        run_id=run_id,
        status="created",
        step="upload",
        meta={
            "pdf": str(pdf_path),
            "teacher_request": teacher_request,
            "q_type": q_type,
            "student_title": student_title,   # NEW: carry through
        }
    )
    _save_state(state)

    app_obj = current_app._get_current_object()
    threading.Thread(
        target=_run_pipeline,
        args=(app_obj, run_id, pdf_path, teacher_request, q_type),
        daemon=True
    ).start()

    return jsonify({"run_id": run_id, "status": "running"}), 202

@workflow.route("/status/<run_id>", methods=["GET"])
def status(run_id: str):
    try:
        state = _load_state(run_id)
    except FileNotFoundError:
        return jsonify({"error": "Unknown run_id"}), 404
    return jsonify(asdict(state))

@workflow.route("/result/<run_id>", methods=["GET"])
def result(run_id: str):
    try:
        state = _load_state(run_id)
    except FileNotFoundError:
        return jsonify({"error": "Unknown run_id"}), 404
    if state.status != "completed" or not state.artifact_path:
        return jsonify({"error": "Result not ready"}), 409
    path = Path(state.artifact_path)
    if not path.exists():
        return jsonify({"error": "Artifact missing"}), 500
    return send_file(path, as_attachment=True)

# ----------------------------- Student quiz pages -----------------------------
def _load_items_for_run(run_id: str) -> List[Dict[str, Any]]:
    state = _load_state(run_id)
    items_path = (state.meta or {}).get("items_path")
    if not items_path:
        raise FileNotFoundError("Items not stored for this run")
    p = Path(items_path)
    if not p.exists():
        raise FileNotFoundError("Items file missing")
    return json.loads(p.read_text(encoding="utf-8"))

def _sanitize_items_for_client(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    clean = []
    for idx, it in enumerate(items):
        stem = (it.get("question") or it.get("question_text") or it.get("prompt") or "").strip()
        entry = {"id": idx, "question": stem}
        if "options" in it and isinstance(it["options"], list):
            entry["options"] = it["options"]
        # Never expose answers/correct keys to client
        clean.append(entry)
    return clean

@workflow.route("/quiz/<run_id>", methods=["GET"])
def quiz(run_id: str):
    # client app; fetches /quiz_data and posts to /grade
    return render_template_string("""<!doctype html><html><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Quiz</title>
<style>
  body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial;background:#f7fafc;margin:0}
  .wrap{max-width:900px;margin:32px auto;padding:0 16px}
  .card{background:#fff;border-radius:16px;box-shadow:0 8px 24px rgba(0,0,0,.06);padding:24px}
  h1{margin-top:0}
  .q{margin:18px 0;padding:16px;border:1px solid #e5e7eb;border-radius:12px;background:#fff}
  .opts{margin-top:10px}
  .opt{display:block;margin:6px 0}
  .sa{width:100%;padding:10px;border:1px solid #e5e7eb;border-radius:8px}
  .btn{display:inline-block;padding:12px 18px;border-radius:10px;background:#3b82f6;color:#fff;border:0;cursor:pointer}
  .muted{color:#475569}
  .center{text-align:center}
</style></head><body>
<div class="wrap">
  <div class="card">
    <h1 id="title">Quiz</h1>
    <div id="list"></div>
    <div class="center" style="margin-top:18px"><button id="submit" class="btn">Submit</button></div>
    <p id="msg" class="muted"></p>
  </div>
</div>
<script>
const list = document.getElementById('list'), msg=document.getElementById('msg');
async function load(){
  const r = await fetch(location.pathname.replace('/quiz/','/quiz_data/')); 
  const data = await r.json();
  document.getElementById('title').textContent = data.title || 'Quiz';
  list.innerHTML='';
  data.items.forEach((it, i)=>{
    const div = document.createElement('div'); div.className='q';
    const stem = document.createElement('div'); stem.textContent = (i+1)+'. '+(it.question||''); div.appendChild(stem);
    if (it.options && Array.isArray(it.options) && it.options.length){
      const opts = document.createElement('div'); opts.className='opts';
      it.options.forEach((opt, j)=>{
        const id = `q${i}_o${j}`;
        const label = document.createElement('label'); label.className='opt'; label.setAttribute('for', id);
        label.innerHTML = `<input type="radio" name="q${i}" id="${id}" value="${opt}"> ${opt}`;
        opts.appendChild(label);
      });
      div.appendChild(opts);
    } else {
      const input = document.createElement('input'); input.className='sa'; input.type='text'; input.name=`q${i}`;
      div.appendChild(input);
    }
    list.appendChild(div);
  });
}
document.getElementById('submit').onclick = async ()=>{
  const inputs = list.querySelectorAll('input');
  const answers = {};
  inputs.forEach(inp=>{
    if(inp.type==='radio'){ if(inp.checked){ answers[inp.name]=inp.value; } }
    else { answers[inp.name]=inp.value; }
  });
  const r = await fetch(location.pathname.replace('/quiz/','/grade/'), {
    method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({answers})
  });
  const res = await r.json();
  msg.textContent = res.message || (`Score: ${res.score}/${res.total}`);
};
load();
</script>
</body></html>""")

@workflow.route("/quiz_data/<run_id>", methods=["GET"])
def quiz_data(run_id: str):
    try:
        items = _load_items_for_run(run_id)
        clean = _sanitize_items_for_client(items)
        state = _load_state(run_id)
        # Use neutral, student-safe title (never expose teacher_request)
        title = (state.meta or {}).get("student_title") or "English Quiz"
        return jsonify({"run_id": run_id, "title": title, "items": clean})
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 404

@workflow.route("/grade/<run_id>", methods=["POST"])
def grade(run_id: str):
    try:
        payload = request.get_json(force=True, silent=True) or {}
        answers = payload.get("answers", {})
        items = _load_items_for_run(run_id)
        score = 0
        total = len(items)
        for i, it in enumerate(items):
            key = f"q{i}"
            user_ans = answers.get(key)
            if user_ans is None:
                continue
            # MCQ/TF
            correct = it.get("correct_answer")
            if isinstance(correct, str):
                if str(user_ans).strip().lower() == correct.strip().lower():
                    score += 1
                continue
            # Short answer (exact match baseline)
            sa = it.get("answer") or it.get("expected_answer")
            if isinstance(sa, str) and str(user_ans).strip().lower() == sa.strip().lower():
                score += 1
        return jsonify({"run_id": run_id, "score": score, "total": total, "message": f"Thanks! Your score: {score}/{total}"}), 200
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 400
