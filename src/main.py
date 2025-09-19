# main.py
import os, json
from ingest import extract_text_from_pdf, chunk_text
from embeddings_index import EmbeddingIndex
from planner import plan_objectives
from generator import generate_items
from evaluator import evaluate_items
from reflexion import analyze_and_suggest
from packager import export_docx, export_pdf_simple, export_gift
from irt_model import SimpleIRT
from src.settings import MAX_REFINEMENT_LOOPS

import torch

torch.set_num_threads(2)  # keep CPU cool
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# PDF file path - make it relative to project root
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PDF = os.path.join(PROJECT_ROOT, "data", "elos.pdf")


def normalize_eval(field):
    """Ensure evaluator output is consistently 'pass' or 'fail'."""
    if isinstance(field, dict):
        return field.get("pass", "fail")
    elif isinstance(field, str):
        return field
    else:
        return "fail"


def run_workflow(teacher_request: str):
    # Ingest
    text = extract_text_from_pdf(DATA_PDF)
    chunks = chunk_text(text)
    print(f"[Ingest] {len(chunks)} chunks created.")

    # Build index
    emb = EmbeddingIndex()
    emb.build(chunks)
    print("[Index] built.")

    # Plan objectives
    print("[Planner] planning objectives...")
    objectives = plan_objectives(teacher_request)
    print("[Planner] returned:", json.dumps(objectives, indent=2, ensure_ascii=False))

    final_items_all = []
    irt = SimpleIRT()

    for obj in objectives:
        desc = obj.get("description", "")
        total = obj.get("count_total", 10)
        dist = obj.get("distribution", {
            "easy": int(total * 0.4),
            "medium": int(total * 0.4),
            "hard": int(total * 0.2)
        })

        for diff_label, ncount in dist.items():
            if ncount <= 0:
                continue

            # Retrieve context
            retrieval = emb.retrieve(desc, k=4)
            context_text = "\n\n".join([t for t, _ in retrieval])
            print(f"[Generate] objective '{desc}' diff '{diff_label}' count {ncount}")

            items = None
            for loop in range(MAX_REFINEMENT_LOOPS):
                # Generate items
                items = generate_items(
                    context_text,
                    obj,
                    q_type="MCQ",
                    difficulty=diff_label,
                    count=ncount
                )

                if not items or not isinstance(items, list):
                    print(f"[Warning] No items generated for {desc}, diff {diff_label}")
                    break

                # Evaluate
                evals = evaluate_items(items, obj)

                # Check if structured
                if not evals or not isinstance(evals, list):
                    print(f"[Warning] Evaluator returned bad output for {desc}, diff {diff_label}")
                    break

                # Naive pass/fail decision
                all_ok = True
                for e in evals:
                    if not isinstance(e, dict):
                        all_ok = False
                        break
                    clarity_val = normalize_eval(e.get("clarity", "fail"))
                    align_val = normalize_eval(e.get("alignment_with_objective", "fail"))
                    if clarity_val != "pass" or align_val != "pass":
                        all_ok = False
                        break

                if all_ok:
                    print(f"[Refinement] loop {loop}: all items passed ✅")
                    break
                else:
                    print(f"[Refinement] loop {loop}: some items failed, refining...")
                    suggestions = analyze_and_suggest(items, evals)
                    # feed suggestions into next generation
                    obj["refinement_feedback"] = suggestions

            # Save items into IRT
            for it in items or []:
                item_id = f"{obj.get('id','obj')}_{len(final_items_all)+1}"
                final_items_all.append(it)
                irt.add_item(item_id, a=1.0, b=0.0)

    # Package outputs
    p_docx = export_docx(final_items_all, filename="final_quiz.docx")
    p_pdf = export_pdf_simple(final_items_all, filename="final_quiz.pdf")
    p_gift = export_gift(final_items_all, filename="final_quiz.gift")
    print("Exported:", p_docx, p_pdf, p_gift)


if __name__ == "__main__":
    teacher_request = (
        "From Unit 4 in the provided textbook (Passive Voice), create 20 assessment items. "
        "Use the textbook as the primary source. "
        "Skills distribution: Grammar 60%, Reading 40%. "
        "Difficulty distribution: 40% easy, 40% medium, 20% hard. "
        "Bloom’s mix: Understand, Apply, Analyze. "
        "Each objective must be grounded in examples and exercises that appear in Unit 4 of the book, "
        "not made-up sentences."
    )

    run_workflow(teacher_request)
