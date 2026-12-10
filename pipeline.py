"""
Handwritten answer sheet pipeline: Extract -> Structure -> Score -> Flag.

Gemini (free tier) version.
Usage:
    pip install google-genai
    set GEMINI_API_KEY (from aistudio.google.com)
    python pipeline_gemini.py rubric_class12.json page1.jpg page2.jpg [...]   # pages in order

Writes results.json and prints a summary table.
"""
import base64
import json
import pathlib
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor

import os
import time

from google import genai
from google.genai import types

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")  # change if AI Studio shows a different model name
N_RUNS = 3                    # scoring runs; spread between them is a confidence signal
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# ---------------------------------------------------------------- helpers

def parse_json(text):
    text = re.sub(r"```(?:json)?", "", text)
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def ask(content, system, temperature=0.0, max_tokens=4000):
    cfg = types.GenerateContentConfig(
        system_instruction=system, temperature=temperature,
        max_output_tokens=max(max_tokens, 8192),   # thinking models spend part of this budget
        response_mime_type="application/json",
    )
    for attempt in range(6):
        try:
            r = client.models.generate_content(model=MODEL, contents=content, config=cfg)
            return parse_json(r.text)
        except Exception as e:
            msg = str(e)
            retryable = any(k in msg for k in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")) or isinstance(e, ValueError)
            if not retryable or attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))   # free tier is rate limited: wait and retry


def image_block(path):
    ext = pathlib.Path(path).suffix.lower().lstrip(".")
    media = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}[ext]
    return types.Part.from_bytes(data=pathlib.Path(path).read_bytes(), mime_type=media)

# ---------------------------------------------------------------- 1. EXTRACT

EXTRACT_SYSTEM = """You transcribe one page of a handwritten exam answer sheet. Return ONLY JSON:
{"lines": [{"text": str, "type": "text|header|crossed_out|margin|diagram",
            "legibility": "clear|fair|poor", "q_header": str|null}]}

Rules:
- One entry per visual line, in reading order. Transcribe exactly what is written, including spelling mistakes. Do NOT correct or complete the student's answer.
- type "header": a line that starts a new question (e.g. "Q2", "2.", "Ans 3)"); set q_header to just the number as a string.
- type "crossed_out": struck-through text. Still transcribe it.
- type "margin": notes written in the margin or outside the main flow.
- type "diagram": for any drawing, write ONE entry describing it and listing any labels you can read, e.g. "Diagram of reflex arc; labels: receptor, spinal cord, effector".
- If a word is unreadable write [ILLEGIBLE] in its place and set legibility "poor". Use "fair" if you had to guess any word.
- If the page begins mid-answer with no question header, do not invent one: q_header stays null.
- Never guess a word you can't read to make the answer look more correct."""


def extract_page(path):
    out = ask([image_block(path), "Transcribe this page."], EXTRACT_SYSTEM)
    return out["lines"]

# ---------------------------------------------------------------- 2. STRUCTURE

HEADER_RE = re.compile(r"^\s*(?:q(?:uestion)?|ans(?:wer)?)?\s*\.?\s*(\d{1,2})\s*[).:\-]", re.I)


def structure(pages):
    """pages: list of line-lists, in page order. Returns {qno: answer_dict}.
    A 'current question' pointer carries across page breaks and diagrams."""
    answers, current, unassigned = {}, None, []

    def slot(q):
        return answers.setdefault(q, {
            "text": [], "crossed_out": [], "margin": [], "diagrams": [],
            "poor": 0, "fair": 0, "spill": False, "header_guessed": False, "pages": set(),
        })

    for pno, lines in enumerate(pages, 1):
        for i, ln in enumerate(lines):
            q = ln.get("q_header")
            m = HEADER_RE.match(ln["text"])
            if q:
                if m:                       # drop "Q2." prefix, keep any answer text after it
                    ln["text"] = ln["text"][m.end():].strip()
            elif m and ln["type"] == "text":
                expected = int(current) + 1 if current else 1
                if int(m.group(1)) == expected:     # regex fallback: only accept the *next* number
                    q = m.group(1)
                    ln["text"] = ln["text"][m.end():].strip()
                    slot(q)["header_guessed"] = True
            if q:
                current = q
                slot(q)
                if not ln["text"]:
                    continue                # bare header line, nothing else to store
            if current is None:
                unassigned.append(ln)
                continue
            a = slot(current)
            a["pages"].add(pno)
            if i == 0 and not q and pno > 1:
                a["spill"] = True           # page started mid-answer: attached by carry-over
            t = ln["type"]
            if t == "crossed_out":
                a["crossed_out"].append(ln["text"])
            elif t == "margin":
                a["margin"].append(ln["text"])
            elif t == "diagram":
                a["diagrams"].append(ln["text"])
                a["text"].append(f"[DIAGRAM: {ln['text']}]")
            else:
                a["text"].append(ln["text"])
            if ln["legibility"] == "poor" or "[ILLEGIBLE]" in ln["text"]:
                a["poor"] += 1
            elif ln["legibility"] == "fair":
                a["fair"] += 1

    for a in answers.values():
        a["pages"] = sorted(a["pages"])
    return answers, unassigned

# ---------------------------------------------------------------- 3. SCORE

SCORE_SYSTEM = """You are a strict but fair examiner. Grade ONE student answer against rubric points.
Judge by MEANING, not wording: a correct idea phrased differently, or in simpler words, counts as present.
Do not give credit for ideas that are not in the answer, and do not penalise spelling or grammar.
Crossed-out text has already been removed. Text in [DIAGRAM: ...] is only a description of a drawing; credit it only if it clearly shows the rubric idea.
For each rubric point return status "present" (fully correct), "partial" (partly correct/incomplete/vague), or "absent", plus a short VERBATIM evidence quote from the answer (empty string if absent).
Return ONLY JSON: {"points": [{"id": str, "status": "present|partial|absent", "evidence": str}]}"""

CREDIT = {"present": 1.0, "partial": 0.5, "absent": 0.0}


def score_once(q, answer_text, qdef, temperature):
    rubric = "\n".join(f"- {p['id']} ({p['marks']} mark): {p['desc']}" for p in qdef["points"])
    prompt = (f"Question: {qdef['text']}\n\nRubric points:\n{rubric}\n\n"
              f"Student answer:\n\"\"\"\n{answer_text or '(no answer found)'}\n\"\"\"")
    out = ask(prompt, SCORE_SYSTEM, temperature=temperature, max_tokens=1500)
    by_id = {p["id"]: p for p in out["points"]}
    total, detail = 0.0, []
    for p in qdef["points"]:
        r = by_id.get(p["id"], {"status": "absent", "evidence": ""})
        st = r["status"] if r["status"] in CREDIT else "absent"
        total += p["marks"] * CREDIT[st]
        detail.append({"id": p["id"], "status": st, "evidence": r.get("evidence", "")})
    return total, detail


def score(q, ans, qdef):
    text = "\n".join(ans["text"]) if ans else ""
    if ans and ans["margin"]:
        text += "\n[MARGIN NOTE (low trust): " + " / ".join(ans["margin"]) + "]"
    temps = [0.0] + [0.7] * (N_RUNS - 1)
    with ThreadPoolExecutor(1) as ex:   # sequential: gentler on free-tier rate limits
        runs = list(ex.map(lambda t: score_once(q, text, qdef, t), temps))
    totals = [r[0] for r in runs]
    return {"score": statistics.median(totals), "runs": totals, "detail": runs[0][1]}

# ---------------------------------------------------------------- 4. FLAG CONFIDENCE

def flag(ans, sc, qdef):
    max_marks = sum(p["marks"] for p in qdef["points"])
    triggers = []  # (severity 2=low / 1=medium, reason)
    if ans is None or not ans["text"]:
        triggers.append((1, "no answer found; may be an extraction/segmentation miss rather than a blank"))
    else:
        if ans["poor"] >= 2:
            triggers.append((2, f"{ans['poor']} illegible/poor lines in the answer"))
        elif ans["poor"] == 1 or ans["fair"] >= 3:
            triggers.append((1, "some handwriting was hard to read"))
        if ans["spill"]:
            triggers.append((1, "answer continues across a page break with no header (attached by carry-over)"))
        if ans["header_guessed"]:
            triggers.append((1, "question header was inferred, not clearly written"))
        if ans["diagrams"]:
            triggers.append((1, "answer includes a diagram that is described, not verified"))
        if ans["crossed_out"]:
            triggers.append((1, "contains crossed-out text that was excluded from scoring"))
    spread = (max(sc["runs"]) - min(sc["runs"])) / max_marks
    if spread >= 0.4:
        triggers.append((2, f"scoring runs disagreed: {sc['runs']}"))
    elif spread > 0:
        triggers.append((1, f"minor disagreement between scoring runs: {sc['runs']}"))
    partials = sum(d["status"] == "partial" for d in sc["detail"])
    if partials >= max(2, len(qdef["points"]) // 2 + 1):
        triggers.append((1, f"{partials} rubric points only partially met"))

    if not triggers:
        return "high", "clean read, consistent scoring across runs"
    sev, reason = max(triggers, key=lambda t: t[0])
    return {2: "low", 1: "medium"}[sev], reason

# ---------------------------------------------------------------- main

def main(rubric_path, page_paths):
    rubric = json.loads(pathlib.Path(rubric_path).read_text())
    with ThreadPoolExecutor(1) as ex:
        pages = list(ex.map(extract_page, page_paths))
    answers, unassigned = structure(pages)

    results = {}
    for q, qdef in rubric["questions"].items():
        ans = answers.get(q)
        sc = score(q, ans, qdef)
        conf, why = flag(ans, sc, qdef)
        results[q] = {
            "transcript": "\n".join(ans["text"]) if ans else "",
            "score": sc["score"], "max": sum(p["marks"] for p in qdef["points"]),
            "points": sc["detail"], "runs": sc["runs"],
            "confidence": conf, "reason": why,
            "extras": {k: ans[k] for k in ("crossed_out", "margin", "diagrams", "pages")} if ans else {},
        }
    out = {"results": results, "unassigned_lines": unassigned, "raw_pages": pages}
    pathlib.Path("results.json").write_text(json.dumps(out, indent=2, default=list))

    print(f"{'Q':<3}{'Score':<9}{'Conf':<8}Reason")
    for q, r in results.items():
        print(f"{q:<3}{r['score']}/{r['max']:<6}{r['confidence']:<8}{r['reason']}")
    if unassigned:
        print(f"\n{len(unassigned)} line(s) could not be assigned to any question (see results.json)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])