# Manual check of the answerer (2026-12-31)

Setup: `src/answerer.py` with Qwen2.5-3B-Instruct (Q4_K_M) served by llama.cpp on a MacBook Air M2,
management-only search, top 5 chunks, temperature 0. The ten questions are in
`eval/manual_questions_20261231.txt`; each was run twice. Every answer was checked against the
chunks it retrieved.

## Results

| # | Question | Verdict | What went wrong |
| --- | --- | --- | --- |
| 1 | TSMC capex in 2026 | Wrong | Gave USD52-56B (from the 2025Q4 and 2026Q1 calls). The 2026 budget was raised to USD60-64B in the 2026Q2 call and reiterated in 2026Q3; both chunks were retrieved. |
| 2 | TSMC Arizona fabs | Right | Second run fully right. The first run described the stage of the first two fabs wrongly. |
| 3 | TSMC 2nm ramp | Partly right | First run right (N2 in volume production since 4Q25, capacity to more than double in 2027). Second run mixed in 3nm fab plans and dated the Arizona 3nm fab 2028; the source says 2H 2027 (2028 is Japan). |
| 4 | TSMC CoWoS capacity | Right | |
| 5 | Margin dilution from overseas fabs | Wrong | Reported 2-3% for 2026 from a 2026Q1 chunk, but that sentence is about the 2nm ramp: the chunk starts mid-sentence, so the subject was cut off. The latest view (2026Q3) is "closer to 2%" for 2026, widening to 3-4% in later years. |
| 6 | MediaTek data center ASIC in 2027 | Partly right | The statements used are right but older. It missed the 2026Q3 view, which was retrieved: about USD16B from this program in 2027, around 20% of the AI accelerator ASIC market. |
| 7 | ASML in 2027 | Wrong (refused) | None of the 5 retrieved chunks mention 2027, but six ASML chunks do (for example, 2027 Low NA EUV close to fully covered by orders, capacity up about 30%). The search missed them. |
| 8 | TSMC and MediaTek smartphone demand next year | Wrong | Turned MediaTek's "market down about 15% in units this year" into next year, dated TSMC's 2025Q4 remark as 2026Q3, and gave no source number for the MediaTek facts. |
| 9 | TSMC stock price at the end of 2027 | Right (refused) | |
| 10 | Samsung 2nm yield | Right (refused) | |

Score: 4 right, 2 partly right, 4 wrong. Both questions that should be refused were refused.

Two questions from earlier the same day:
- "What does management expect for AI demand next year?" was answered but overstated: it said
  "extremely robust next year", while management described current demand, and it left out the
  only 2027 remark (prudent business planning going into 2027).
- "Are customers holding too much inventory?" was correctly refused, but the search missed
  C.C. Wei's 2026Q2 remark about chips being put into inventory.

Other observations:
- Same question, same chunks, temperature 0, yet the two runs wrote different answers for all seven
  answered questions, and question 3 cited different chunks. The refusals were identical.
- Answers often have no [n] after each sentence; the source list then comes only from the
  evidence field, so it is not clear which sentence came from which source.

## Causes and fixes to try in step 9

1. Older quarters win (questions 1, 6, 8). The 5 chunks are ordered by search score, not by date.
   Try: order them newest first and mark the latest quarter in the prompt.
2. Chunks cut mid-sentence (question 5). Try: split on sentence boundaries with one sentence of
   overlap, then rebuild the index.
3. The search misses years and names (question 7, inventory). Try: add BM25 keyword search and
   merge the results (already planned for step 9).
4. Facts placed under the wrong year, quarter or company (questions 8, 3). Try: require a source
   number after every sentence and have the code flag sentences without one, and companies that
   appear in the answer without a cited source from that company.
5. Different answers at temperature 0. Try: one server slot and no prompt reuse, or run every test
   question twice and record both answers.
6. A 3B model follows long instructions loosely. If memory allows, compare a 7B model on the same
   questions (tight on an 8 GB Mac).

## Round 2 (2027-01-01), after the first fixes

Changes: sources ordered newest call first with the year each call was held, the words
before a chunk that starts mid-sentence, the question before a Q&A answer, a keyword
search (BM25) when the first 5 chunks are not enough, warnings for sentences without a
source number, and no prompt reuse on llama.cpp. The same 12 questions (these 10 plus the
two from earlier) were run twice.

| # | Question | Round 1 | Round 2 | Notes on round 2 |
| --- | --- | --- | --- | --- |
| 1 | TSMC capex in 2026 | Wrong | Wrong | Still USD52-56B, and now says 2026Q3 "reiterated" it, although that chunk says USD60-64B. |
| 2 | TSMC Arizona fabs | Right | Right | |
| 3 | TSMC 2nm ramp | Partly right | Right | Core facts right; adds an unrelated paragraph on mature nodes. |
| 4 | TSMC CoWoS capacity | Right | Partly right | Facts right, but leaves out "packaging capacity is so tight that it limits customers' growth". |
| 5 | Margin dilution from overseas fabs | Wrong | Wrong | Now refused, saying there is no number for "this year or next year", although the sources give about 2% for 2026 widening to 3-4%. |
| 6 | MediaTek data center ASIC in 2027 | Partly right | Right | Leads with the newest view: about USD16B in 2027. |
| 7 | ASML in 2027 | Wrong (refused) | Wrong (refused) | The keyword search now finds the 2027 chunks (Low NA EUV close to fully booked, capacity +30%), but the LLM says these are not expectations. |
| 8 | TSMC and MediaTek smartphone demand next year | Wrong | Wrong | Reads "strong demand for N2 from smartphones" as a smartphone market view and "our view remains unchanged" as "shipments unchanged". |
| 9 | TSMC stock price at the end of 2027 | Right (refused) | Wrong | Refused at first; with 10 chunks after the keyword search it predicted a positive stock price outlook. |
| 10 | Samsung 2nm yield | Right (refused) | Right (refused) | |

Round 2: 4 right, 1 partly right, 5 wrong (round 1: 4, 2, 4). Earlier questions: "AI demand
next year" partly right (now cites "very strong through 2029-2030", still leaves out the 2027
caution); "customers' inventory" refused, and the keyword search now finds C.C. Wei's remark.

What worked: both passes gave word-for-word the same answers for all 12 questions; the
newest quarter now leads for question 6; the keyword search finds what the first search
missed (questions 7 and inventory).

What did not: the 3B model still misreads numbers and dates (questions 1 and 8), refuses
when the answer is there (5 and 7), and with more chunks it predicted a stock price (9).
More instructions and more chunks did not make it read more carefully.

Fixed right after round 2 (not yet run): predictions count as not answerable, the date only
applies when the question says "this year" or "next year", and plans, targets and guidance
count as a view.

Next:
- Step 8: number questions such as capex guidance go to the guidance table, not the LLM.
- Step 9: compare a larger model on the same questions (a local 7B model is tight on an
  8 GB Mac; a hosted model needs an API key).

Quick check of the last fixes (2027-01-01, two questions):
- TSMC stock price at the end of 2027: refused again, also after the keyword search added
  5 chunks. Fixed.
- Margin dilution from overseas fabs: now answered. The long-term part is right (2-3% in the
  early stages, widening to 3-4% later), but it says the 2026Q3 call gave 2-3% for 2026; that
  call says "closer to 2%". Partly right (round 2: refused).
