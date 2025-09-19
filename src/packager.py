# src/packager.py
import os
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from src.settings import OUTPUT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)

def _resolve_stem(it, default="Choose the correct answer."):
    stem = (it.get("question") or it.get("question_text") or it.get("prompt") or "").strip()
    return stem if stem else default

def export_docx(items, filename="quiz.docx", out_dir: str | None = None):
    target_dir = out_dir or OUTPUT_DIR
    os.makedirs(target_dir, exist_ok=True)
    doc = Document()
    doc.add_heading("Generated Quiz", level=1)
    for i, it in enumerate(items, 1):
        stem = _resolve_stem(it)
        doc.add_paragraph(f"Q{i}. {stem}")
        opts = it.get('options', [])
        for j, opt in enumerate(opts, ord('A')):
            doc.add_paragraph(f"    {chr(j)}. {opt}")
        doc.add_paragraph(f"Answer: {it.get('correct_answer','')}")
        doc.add_paragraph(f"Rationale: {it.get('rationale','')}")
        doc.add_paragraph("\n")
    path = os.path.join(target_dir, filename)
    doc.save(path)
    return path

def export_pdf_simple(items, filename="quiz.pdf", out_dir: str | None = None):
    target_dir = out_dir or OUTPUT_DIR
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, filename)
    c = canvas.Canvas(path, pagesize=A4)
    y = 800; c.setFont("Helvetica", 11)
    for i,it in enumerate(items,1):
        q = f"{i}. {_resolve_stem(it)}"
        c.drawString(40, y, q); y -= 18
        for j,opt in enumerate(it.get('options', []), ord('A')):
            c.drawString(60, y, f"{chr(j)}. {opt}"); y -= 16
        y -= 8
        if y < 80: c.showPage(); y = 800
    c.save()
    return path

def export_gift(items, filename="quiz.gift", out_dir: str | None = None):
    target_dir = out_dir or OUTPUT_DIR
    os.makedirs(target_dir, exist_ok=True)
    lines = []
    for i,it in enumerate(items,1):
        q = _resolve_stem(it).replace('\n',' ')
        opts = it.get('options',[])
        correct = it.get('correct_answer','')
        lines.append(f"::Q{i}:: {q} {{")
        for opt in opts:
            lines.append(f"={opt}" if opt.strip()==correct.strip() else f"~{opt}")
        lines.append("}\n")
    path = os.path.join(target_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path

def package(gen_out, eval_out, **context):
    items = gen_out.get("items", [])
    out_dir = context.get("outputs_dir") or OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = export_docx(items, filename="final_quiz.docx", out_dir=out_dir)
    return path
