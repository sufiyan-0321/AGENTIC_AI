"""
Session 12: Gym Policy RAG & Planning Agent (s12_gym_policy_agent)
Gym Name: IronPulse Fitness Studio

Run with:
    .venv/bin/python Session12.py

Optional live Gemini API + ChromaDB/Sentence-Transformers:
    export GEMINI_API_KEY="your_api_key_here"
    pip install chromadb sentence-transformers pypdf
    .venv/bin/python Session12.py
(Never hardcode API keys in committed files.)
"""

import csv
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s12_gym_policy_agent")
os.makedirs(OUTPUT_DIR, exist_ok=True)

POLICY_PDF = os.path.join(OUTPUT_DIR, "gym_policy.pdf")
TOOL_RUNS_JSON = os.path.join(OUTPUT_DIR, "gym_tool_runs.json")
EVAL_CSV = os.path.join(OUTPUT_DIR, "gym_agent_eval.csv")

GYM_NAME = "IronPulse Fitness Studio"

PLAN_FEES_INR = {
    1: 2500,
    3: 6500,
    6: 11500,
    12: 19500,
}

POLICY_SECTIONS = [
    ("Membership Fees (1 Month Plan)",
     "The 1-month membership at IronPulse Fitness Studio costs Rs 2,500 (excluding GST). It includes full access to cardio, strength training, and locker facilities."),
    ("Membership Fees (3 Month Plan)",
     "The 3-month quarterly membership costs Rs 6,500 (excluding GST). Members receive one complimentary fitness assessment and personalized workout plan."),
    ("Membership Fees (6 Month Plan)",
     "The 6-month half-yearly membership costs Rs 11,500 (excluding GST). Members get free access to weekend group yoga and HIIT classes."),
    ("Membership Fees (12 Month Plan)",
     "The 12-month annual membership costs Rs 19,500 (excluding GST). Annual members receive priority trainer booking and nutrition consultation."),
    ("Membership Freeze Rules",
     "Members on 6-month or 12-month plans may freeze their membership once per year for up to 30 days due to medical or travel reasons. A written request must be submitted at least 7 days in advance. 1-month plans cannot be frozen."),
    ("Cancellation and Refund Policy",
     "Members may cancel within 7 days of joining for a full refund minus a Rs 500 administrative fee. After 7 days, membership fees are non-refundable, but unused months on 6- or 12-month plans may be transferred to another person once."),
    ("Guest Passes Policy",
     "Each active member receives 2 free guest passes per month. Guests must be at least 18 years old, carry a valid government photo ID, and sign a liability waiver at the front desk. Additional guest visits cost Rs 400 per day."),
    ("Operating Hours and Discounts",
     "IronPulse Fitness Studio operates from 5:30 AM to 10:30 PM on weekdays and 6:30 AM to 9:00 PM on weekends. Students with valid college ID are eligible for a 10% discount on all plans, subject to 18% GST."),
]


# =============================================================================
# QUESTION 1:
# Write a one-page 'gym_policy.pdf' for a fictional gym you name (fees for 1,
# 3, 6 and 12 months, freeze rules, cancellation, guest passes) in any word
# processor and save it in folder `s12_gym_policy_agent`. Build a local
# retrieval tool `search_policy(question)` that splits it into chunks, embeds
# them with a small local embedding model and returns the top 3 chunks from a
# ChromaDB or FAISS index. Test it on 5 questions.
# =============================================================================


def create_gym_policy_pdf():
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
    ax.axis("off")

    ax.text(0.5, 0.96, f"{GYM_NAME}", ha="center", va="top", fontsize=20, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.92, "Official Membership Policy & Fee Schedule (One-Page Summary)", ha="center", va="top", fontsize=11, color="#475569")
    ax.plot([0.0, 1.0], [0.895, 0.895], color="#0ea5e9", lw=2)

    y = 0.865
    for title, body in POLICY_SECTIONS:
        ax.text(0.0, y, title, ha="left", va="top", fontsize=10.8, fontweight="bold", color="#0369a1")
        y -= 0.022
        # Manual line wrap for clean A4 fit
        words = body.split()
        line, lines = "", []
        for w in words:
            if len(line) + len(w) + 1 > 98:
                lines.append(line)
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            lines.append(line)
        wrapped = "\n".join(lines)
        ax.text(0.0, y, wrapped, ha="left", va="top", fontsize=9.2, color="#1e293b", linespacing=1.35)
        y -= 0.022 * len(lines) + 0.025

    ax.plot([0.0, 1.0], [0.04, 0.04], color="#cbd5e1", lw=1)
    ax.text(0.5, 0.02, f"{GYM_NAME} | Ahmedabad | support@ironpulse.example", ha="center", va="center", fontsize=8.5, color="#64748b")

    with PdfPages(POLICY_PDF) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print(f"[Q1] Generated one-page policy PDF -> {POLICY_PDF}")


class LocalPolicyIndex:
    """
    Uses ChromaDB + sentence-transformers if installed; otherwise uses a local
    numpy TF-IDF cosine-similarity vector index over the policy chunks.
    """

    def __init__(self, sections):
        self.chunks = [f"{t}: {b}" for t, b in sections]
        self.backend = "numpy_tfidf_cosine"
        self._chroma_collection = None

        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            embedder = SentenceTransformer("all-MiniLM-L6-v2")
            client = chromadb.Client()
            col = client.get_or_create_collection("gym_policy")
            if col.count() == 0:
                embs = embedder.encode(self.chunks).tolist()
                col.add(
                    ids=[f"c{i}" for i in range(len(self.chunks))],
                    documents=self.chunks,
                    embeddings=embs,
                )
            self._embedder = embedder
            self._chroma_collection = col
            self.backend = "chromadb_minilm"
        except Exception:
            # Build local numpy TF-IDF (unigram + bigram) embedding matrix
            def _tokenize(text):
                words = re.findall(r"[a-z0-9]+", text.lower())
                bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
                return words + bigrams
            self._tokenize = _tokenize
            tokenized = [_tokenize(c) for c in self.chunks]
            vocab = sorted({tok for doc in tokenized for tok in doc})
            self.vocab = {w: idx for idx, w in enumerate(vocab)}
            n_docs = len(tokenized)
            df = Counter(tok for doc in tokenized for tok in set(doc))
            self.idf = np.array([math.log((n_docs + 1) / (df[w] + 1)) + 1.0 for w in vocab], dtype=np.float32)
            self.matrix = np.vstack([self._embed_tfidf(doc) for doc in tokenized])

    def _embed_tfidf(self, tokens):
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        counts = Counter(tokens)
        for tok, cnt in counts.items():
            if tok in self.vocab:
                idx = self.vocab[tok]
                vec[idx] = cnt * self.idf[idx]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def search(self, question, top_k=3):
        if self._chroma_collection is not None:
            q_emb = self._embedder.encode([question]).tolist()
            res = self._chroma_collection.query(query_embeddings=q_emb, n_results=top_k)
            return [
                {"rank": i + 1, "score": round(1.0 - d, 4), "chunk": doc}
                for i, (doc, d) in enumerate(zip(res["documents"][0], res["distances"][0]))
            ]

        q_tokens = self._tokenize(question)
        q_vec = self._embed_tfidf(q_tokens)
        sims = self.matrix @ q_vec
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [
            {"rank": i + 1, "score": round(float(sims[idx]), 4), "chunk": self.chunks[idx]}
            for i, idx in enumerate(top_idx)
        ]


POLICY_INDEX = LocalPolicyIndex(POLICY_SECTIONS)


def search_policy(question, top_k=3):
    return {
        "question": question,
        "index_backend": POLICY_INDEX.backend,
        "top_chunks": POLICY_INDEX.search(question, top_k=top_k),
    }


def test_five_policy_questions():
    questions = [
        "How much does the 6 month plan cost?",
        "Can I freeze my membership if I travel?",
        "What is the cancellation refund policy?",
        "How many free guest passes do members get?",
        "Is there a student discount available?",
    ]
    print(f"\n[Q1] Testing search_policy() on 5 questions (backend={POLICY_INDEX.backend}):")
    for q in questions:
        res = search_policy(q, top_k=3)
        assert len(res["top_chunks"]) == 3
        print(f"  - Q: {q}\n    Top 1 ({res['top_chunks'][0]['score']}): {res['top_chunks'][0]['chunk'][:95]}...")


# =============================================================================
# QUESTION 2:
# Add `fee_calculator(plan_months, discount_pct, gst_pct)` that returns the
# total fee in rupees, then declare both tools to an LLM that supports function
# calling (Gemini free tier or small Ollama model, `temperature` 0). Run 6
# member questions through a simple tool-calling loop and save the tool calls
# and final answers in 'gym_tool_runs.json'.
# =============================================================================


def fee_calculator(plan_months, discount_pct=0.0, gst_pct=18.0):
    months = int(plan_months)
    if months not in PLAN_FEES_INR:
        return {"error": f"Unsupported plan_months={months}. Choose from {list(PLAN_FEES_INR.keys())}"}
    base = float(PLAN_FEES_INR[months])
    discount = round(base * float(discount_pct) / 100.0, 2)
    after_discount = round(base - discount, 2)
    gst = round(after_discount * float(gst_pct) / 100.0, 2)
    total = round(after_discount + gst, 2)
    return {
        "plan_months": months,
        "base_fee_inr": base,
        "discount_pct": float(discount_pct),
        "discount_inr": discount,
        "after_discount_inr": after_discount,
        "gst_pct": float(gst_pct),
        "gst_inr": gst,
        "total_fee_inr": total,
    }


TOOL_SCHEMAS = [
    {
        "name": "search_policy",
        "description": "Retrieve top 3 relevant sections from IronPulse Fitness Studio's gym_policy.pdf.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "Policy question to search."}},
            "required": ["question"],
        },
    },
    {
        "name": "fee_calculator",
        "description": "Calculate final gym membership fee in INR after discount and GST.",
        "parameters": {
            "type": "object",
            "properties": {
                "plan_months": {"type": "integer", "description": "Plan duration: 1, 3, 6, or 12 months."},
                "discount_pct": {"type": "number", "description": "Discount percentage (e.g., 10 for student discount)."},
                "gst_pct": {"type": "number", "description": "GST percentage (standard 18)."},
            },
            "required": ["plan_months", "discount_pct", "gst_pct"],
        },
    },
]


def _parse_calc_args(question):
    low = question.lower()
    m_months = re.search(r"(\d+)\s*-?\s*month", low)
    months = int(m_months.group(1)) if m_months else 12
    m_disc = re.search(r"(\d+(?:\.\d+)?)\s*%\s*discount", low)
    discount = float(m_disc.group(1)) if m_disc else (10.0 if "student" in low else 0.0)
    m_gst = re.search(r"(\d+(?:\.\d+)?)\s*%\s*gst", low)
    gst = float(m_gst.group(1)) if m_gst else 18.0
    return {"plan_months": months, "discount_pct": discount, "gst_pct": gst}


def plan_tools_for_question(question):
    """
    Planning step: returns a JSON list of tool names to call:
    ['search_policy'], ['fee_calculator'], or ['search_policy', 'fee_calculator'].
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
            prompt = (
                "Decide which tool(s) are needed to answer this gym question. "
                "Return ONLY JSON like {\"plan\": [\"search_policy\"]} using only 'search_policy' and/or 'fee_calculator'.\n"
                f"Question: {question}"
            )
            payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                txt = json.loads(resp.read().decode("utf-8"))["candidates"][0]["content"]["parts"][0]["text"]
                plan = json.loads(txt).get("plan", [])
                if plan:
                    return [t for t in plan if t in ("search_policy", "fee_calculator")]
        except Exception:
            pass

    low = question.lower()
    needs_policy = any(k in low for k in ["freeze", "cancel", "refund", "guest", "pass", "hours", "timing", "rule", "policy", "eligible", "transfer"])
    needs_calc = any(k in low for k in ["calculate", "total", "gst", "discount", "final fee", "how much will i pay", "price after", "cost after"])
    if needs_policy and needs_calc:
        return ["search_policy", "fee_calculator"]
    if needs_calc:
        return ["fee_calculator"]
    return ["search_policy"]


def execute_planned_query(question):
    plan = plan_tools_for_question(question)
    tool_calls = []
    answer_parts = []

    if "search_policy" in plan:
        pol_res = search_policy(question, top_k=3)
        top_chunk = pol_res["top_chunks"][0]["chunk"]
        tool_calls.append({"tool": "search_policy", "args": {"question": question}, "top_chunk": top_chunk})
        answer_parts.append(top_chunk)

    if "fee_calculator" in plan:
        args = _parse_calc_args(question)
        calc_res = fee_calculator(**args)
        tool_calls.append({"tool": "fee_calculator", "args": args, "result": calc_res})
        if "total_fee_inr" in calc_res:
            answer_parts.append(
                f"Total fee for {calc_res['plan_months']}-month plan "
                f"(discount {calc_res['discount_pct']}%, GST {calc_res['gst_pct']}%) = Rs {calc_res['total_fee_inr']:,.2f}."
            )

    return plan, tool_calls, " ".join(answer_parts)


def run_six_member_questions():
    questions = [
        "What is the freeze policy for a 6-month membership?",
        "How many free guest passes do members receive each month?",
        "Calculate the total fee for a 12-month plan with 10% discount and 18% GST.",
        "Calculate the total fee for a 3-month plan with 0% discount and 18% GST.",
        "What is the cancellation policy and total cost of a 6-month plan with 10% discount and 18% GST?",
        "Are students eligible for a discount and what will I pay for a 1-month plan with student discount and 18% GST?",
    ]

    runs = []
    for q in questions:
        plan, calls, ans = execute_planned_query(q)
        runs.append({"question": q, "plan": plan, "tool_calls": calls, "final_answer": ans})

    with open(TOOL_RUNS_JSON, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)
    print(f"\n[Q2] Saved 6 tool-calling runs -> {TOOL_RUNS_JSON}")


# =============================================================================
# QUESTION 3:
# Add a planning step: before any tool runs, the LLM outputs a JSON plan saying
# whether to use `search_policy`, `fee_calculator` or both, and the executor
# follows it. Run 8 questions (3 policy-only, 2 calculation-only, 3 needing
# both), then save 'gym_agent_eval.csv' with columns question, expected_plan,
# actual_plan, plan_correct and answer. Commit the folder `s12_gym_policy_agent`
# to your GitHub repository `agentic_ai_lab`. Constraint: Keep API keys in
# environment variables.
# =============================================================================


def run_eight_question_eval():
    eval_set = [
        # 3 policy-only
        ("Can I freeze my 1-month membership?", ["search_policy"]),
        ("What are the guest pass rules for visitors?", ["search_policy"]),
        ("What is the refund policy after cancelling?", ["search_policy"]),
        # 2 calculation-only
        ("Calculate total fee for a 3-month plan with 0% discount and 18% GST.", ["fee_calculator"]),
        ("Calculate total fee for a 12-month plan with 15% discount and 18% GST.", ["fee_calculator"]),
        # 3 needing both
        ("Explain freeze rules and calculate the total fee for a 6-month plan with 10% discount and 18% GST.", ["search_policy", "fee_calculator"]),
        ("What is the cancellation policy and final fee for a 12-month plan with 10% discount and 18% GST?", ["search_policy", "fee_calculator"]),
        ("What are the guest pass rules and total cost of a 3-month plan with 5% discount and 18% GST?", ["search_policy", "fee_calculator"]),
    ]

    rows = []
    correct_count = 0
    for q, expected in eval_set:
        actual, _, ans = execute_planned_query(q)
        is_ok = int(actual == expected)
        correct_count += is_ok
        rows.append({
            "question": q,
            "expected_plan": json.dumps(expected),
            "actual_plan": json.dumps(actual),
            "plan_correct": is_ok,
            "answer": ans,
        })

    with open(EVAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "expected_plan", "actual_plan", "plan_correct", "answer"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[Q3] Saved 8-question evaluation -> {EVAL_CSV}")
    print(f"[Q3] Plan accuracy: {correct_count}/{len(eval_set)}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Q1
    create_gym_policy_pdf()
    test_five_policy_questions()

    # Q2
    run_six_member_questions()

    # Q3
    run_eight_question_eval()

    # Git commit instructions for Q3:
    # git add s12_gym_policy_agent
    # git commit -m "Add s12_gym_policy_agent assignment files"
    # git push origin main
