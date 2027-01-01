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
