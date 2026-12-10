# Handwritten Answer Sheet Scoring Pipeline

A small, timed pipeline that reads a handwritten exam script, splits it by question, scores each answer against a rubric by meaning, and flags the answers a human should double-check.

- **Subject:** Class 12 Science (Physics, Chemistry, Biology)
- **Input:** 2 photographed pages of my own handwritten answer sheet (`sheets/page1.jpg`, `sheets/page2.jpg`)
- **Answer key:** `rubric.json` (4 questions, 12 marks, each split into marked points)
- **Model:** Google Gemini (free tier) through the `google-genai` library

## How to run

```
python -m pip install google-genai
# set your key (PowerShell):  $env:GEMINI_API_KEY="your-key"
python pipeline.py rubric.json sheets/page1.jpg sheets/page2.jpg
```

Output: a table in the terminal and the full detail in `results.json`.
The key is read from an environment variable and is never stored in the code.

## Sample sheet

I wrote the sheet myself so I know the true content and could plant the hard cases the brief asks for:

| Question | Content | Planted difficulty |
|---|---|---|
| Q1 Lenz's law | Correct, in my own words | Paraphrase should still earn full marks |
| Q2 Colour of transition metals | Half-correct (reason given, no example) | Partial answer, plus a margin note |
| Q3 DNA replication | Correct | Starts at the bottom of page 1 and continues on page 2 with no header; a replication-fork diagram sits in the middle |
| Q4 Photoelectric effect | Correct | A wrong equation crossed out, and one deliberately messy line |

## How it works

1. **Extract.** Each page photo goes to a vision model that returns one entry per line with a type (`text`, `header`, `crossed_out`, `margin`, `diagram`), a legibility rating (`clear`, `fair`, `poor`) and an optional question number. Unreadable words are written as `[ILLEGIBLE]`, and the model is told never to guess or correct the student.
2. **Structure.** Lines from all pages are processed in order with a "current question" pointer that carries across page breaks and diagrams. A page that starts without a header is attached to the previous question and recorded as a spillover. If the model misses a header, a regex fallback accepts only the next expected number. Crossed-out text and margin notes are stored separately; crossed-out text is excluded from scoring.
3. **Score.** An LLM judge grades each rubric point as `present`, `partial` or `absent`, quoting evidence from the answer. Marks are summed in code (present = full, partial = half). The judge is told to grade meaning, not wording. Scoring runs 3 times (one at temperature 0, two at 0.7) and the median is used.
4. **Flag confidence.** A transparent rule list starts at `high` and downgrades on triggers. The one-line reason comes from the strongest trigger.

| Trigger | Effect |
|---|---|
| 2 or more illegible lines | low |
| Scoring runs differ by 40% of the marks or more | low |
| 1 illegible line, or an uncertain (`fair`) line | medium |
| Answer continues across a page break with no header | medium |
| Header inferred by regex, not clearly written | medium |
| Answer contains a diagram (described, not verified) | medium |
| Answer contains crossed-out text | medium |
| Minor disagreement between scoring runs | medium |
| Most rubric points only partially met | medium |
| No answer found (could be an extraction miss) | medium |

## Results

### Results (run 1, the only completed run)

| Q | Score | Flag | Reason shown |
|---|---|---|---|
| 1 | 3.0/3 | high | clean read, consistent scoring across runs |
| 2 | 1.0/2 | high | clean read, consistent scoring across runs |
| 3 | 4.0/4 | medium | answer continues across a page break with no header (attached by carry-over) |
| 4 | 3.0/3 | high | clean read, consistent scoring across runs |

### Expected versus actual

| Q | Expected flag | Actual (run 1) | Verdict |
|---|---|---|---|
| 1 | high | high | Matches |
| 2 | high or medium | high | Reasonable: the answer is incomplete but the system is confident about that; the lost mark is a content gap, not uncertainty |
| 3 | medium | medium | Spillover was caught. [CHECK: was the diagram detected? yes] |
| 4 | medium or low | high | **Miss.** See below |

### A failure I found

In run 1 the crossed-out equation in Q4 was not detected. The model transcribed it as an ordinary line (marked `fair` legibility), so the wrong equation went to the scorer as part of the answer, and the answer was flagged `high`. The score was still 3/3 because the correct equation was also present, but the pipeline did not know the answer contained a struck-out line, which is exactly the kind of case a human should see.

Cause: the extraction prompt only said that struck-through text should be transcribed, without insisting on labelling it or separating it from the neighbouring line, and the flag logic ignored a single uncertain line.

Proposed fixes (not applied in the submitted code, and untested):
1. Strengthen the `crossed_out` instruction in the extraction prompt: always label struck-through text, never merge it into a neighbouring line, and split mixed lines.
2. Make a single uncertain (`fair`) line enough for a medium flag. At the moment the code needs 3 such lines before it downgrades.

I identified the cause from `results.json`: Q4 had an empty `crossed_out` list, and the wrong equation appeared in the transcript as a normal `text` line with `fair` legibility. I did not apply the fixes because my free-tier API quota ran out before I could rerun and verify them, and I preferred to submit code that exactly matches the results shown.

### Run 2

Not done. The free-tier daily quota (20 requests per day per model) was exhausted, so no second run was completed. All results above come from a single run of the code in this repository.

## Limitations (honest list)

- **The legibility rating is the model's own opinion**, so it is a proxy for uncertainty, not a calibrated probability. The run 1 miss on the crossed-out line shows it can be confidently wrong.
- **Diagrams are only described, not graded.** The scorer sees a text description of the drawing, so it cannot check whether labels are placed correctly. Any answer with a diagram is flagged medium for that reason.
- **LLM judging can be inconsistent.** Running the judge 3 times and comparing the results is a cheap check, but it does not catch a mistake the model makes every time.
- **Tiny sample.** One handwriting style, one sheet, 4 questions. These results show the pipeline works on these cases, not that it is accurate in general.
- **Rubric quality limits everything.** I wrote the answer key myself, and a different reading of the points would change the scores.
- **Free-tier model:** requests are slow and rate limited, so the script waits and retries.

## What I would do next

- Test on many more handwriting styles and compare against marks from two human evaluators.
- Use word-level confidence from a dedicated handwriting-recognition model alongside the language model.
- Grade diagrams separately by comparing labelled parts against a checklist.
- Calibrate the flag thresholds on real data so that "low" actually means "a human disagrees more often".
- Build a review screen showing the scan next to the transcript, score and flag, with an easy override.

## Files

```
pipeline.py            the pipeline (extract, structure, score, flag)
rubric_class12.json    answer key
sheets/                my handwritten sample pages
results.json           output of the run described above (run 1)
README.md              this file
```