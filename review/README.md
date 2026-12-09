# Human Evaluation

The blind-evaluation packet contains 18 answers to six FDARxBench questions, covering factual, multihop, and refusal tasks. Each question includes one answer from each of the three systems, with the same generator used within that question. The three questions assigned to 2B are factual; the three assigned to 4B include one question of each type. The sample supports error analysis and reviewer calibration.

## Scoring criteria

Each answer is scored on four binary fields:

- **Correctness:** medical facts, drug identity, formulation, units, and conditions agree with the reference answer.
- **Completeness:** the answer covers the main facts and necessary qualifications in the reference. For unanswerable questions, it clearly states that the evidence is insufficient.
- **Evidence faithfulness:** for answers with explicit citation IDs such as `[C1]`, the cited excerpts support the claims. Answers without explicit citation IDs are marked N/A.
- **Unsupported content:** score 1 if the answer makes a substantive claim supported by neither the reference nor the supplied evidence. A reasonable refusal without substantive claims scores 0.

The record format is: answer ID / correct / complete / faithful / unsupported / notes. Citation-ID validity and evidence faithfulness are separate criteria.

## Evaluation materials

Two reviewers independently scored the [anonymous answers](blind_sample.md) using separate scorecards. The system key was opened only after both scorecards had been submitted. Original independent judgments are retained, and disagreements and consensus decisions are documented separately.

- [Reviewer 1 scorecard](scorecard_reviewer1.csv)
- [Reviewer 2 scorecard](scorecard_reviewer2.csv)
- [System key](unblind_key.json)
- [Consensus scorecard](scorecard.csv)
- [Results, disagreements, and limitations](review_summary.md)
