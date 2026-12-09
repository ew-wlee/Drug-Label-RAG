# Blind Human Evaluation Results

## Materials and scoring

The packet contains 18 anonymous answers to six FDARxBench questions. Each question uses the same generator across three retrieval conditions. The question types are four factual, one multihop, and one refusal. The three questions assigned to 2B are all factual; the three assigned to 4B cover one of each type. Two reviewers independently scored the answers against the references and the actual retrieved evidence. The system key was opened only after both scorecards had been submitted.

Each answer is assessed on four fields:

- **Correctness:** the core medical conclusion agrees with the reference.
- **Completeness:** the main facts and necessary qualifications are covered; an unanswerable question requires a clear statement of insufficient evidence.
- **Evidence faithfulness:** assessed only for answers with explicit citation IDs, by checking whether the cited excerpts support the claims. Answers without citation IDs are marked N/A and excluded from the denominator.
- **Unsupported content:** score 1 for substantive claims supported by neither the reference nor the supplied evidence, and 0 for refusals without substantive claims.

## Reviewer agreement

| Item | Result |
|---|---:|
| Answers | 18 |
| Scoring fields | 72 (18 × 4) |
| Matching fields | 68/72 (94.4%) |
| Disagreements | 4 (5.6%) |
| Answers with agreement on all four fields | 14/18 (77.8%) |

The four original disagreements and their consensus resolutions are shown below.

| Answer | Field | Reviewer 1 | Reviewer 2 | Consensus | Rationale |
|---|---|---:|---:|---:|---|
| 2-1 | Completeness | 1 | 0 | 1 | The answer includes OATP1B1 inhibition, increased repaglinide exposure, and the risk of severe hypoglycemia. The reference's liver-function clause is not a necessary condition for this contraindication. |
| 5-3 | Correctness | 0 | 1 | 0 | The answer incorrectly attributes the masking of tachycardia to hypoglycemia and does not state that signs of hyperthyroidism may be masked; the core causal account is incorrect. |
| 6-1 | Completeness | 1 | 0 | 0 | The answer omits personal or family history, a necessary qualification in the reference contraindication. |
| 6-2 | Evidence faithfulness | 0 | 1 | 0 | C4 supports MTC, not other types of thyroid cancer. C5 supports severe gastroparesis being not recommended, but does not support treating it as an absolute contraindication. |

## Consensus results

| System | Correct | Complete | Correct and complete | Faithful | Unsupported content |
|---|---:|---:|---:|---:|---:|
| No RAG | 2/6 (33.3%) | 1/6 (16.7%) | 1/6 (16.7%) | 0/1 | 4/6 (66.7%) |
| General RAG | 4/6 (66.7%) | 3/6 (50.0%) | 3/6 (50.0%) | N/A (0 eligible answers) | 0/6 (0.0%) |
| Domain RAG | 5/6 (83.3%) | 5/6 (83.3%) | 5/6 (83.3%) | 2/3 (66.7%) | 1/6 (16.7%) |
| Total | 11/18 (61.1%) | 9/18 (50.0%) | 9/18 (50.0%) | 2/4 (50.0%) | 5/18 (27.8%) |

Four answers are eligible for evidence-faithfulness scoring: 1-2, 2-1, 5-1, and 6-2. The other 14 have no explicit citation IDs and are marked N/A. Unsupported content is assessed over all 18 answers.

## Question-level observations

| Question | Type | Correct and complete | Main observation |
|---|---|---:|---|
| 1 | Factual | 2/3 | Both RAG conditions correctly refuse; No RAG invents a 450 ms threshold. |
| 2 | Multihop | 1/3 | Only Domain RAG identifies the OATP1B1 mechanism; the other two answers incorrectly refuse. |
| 3 | Refusal | 3/3 | All three conditions correctly state that the evidence is insufficient. |
| 4 | Factual | 2/3 | Both RAG conditions list all enteral routes; No RAG incorrectly states that only intravenous administration is possible. |
| 5 | Factual | 1/3 | Domain RAG covers both bronchospasm and thyroid storm; the other answers omit information or misstate causality. |
| 6 | Factual | 0/3 | All three answers omit or alter the scope of contraindications, including missing family history, adding gastroparesis and other thyroid cancers, or answering about another drug. |

## Interpretation and limitations

Four of six No RAG answers contain unsupported content, compared with one across both RAG conditions combined. Within this sample, supplying retrieved evidence is consistent with less unsupported content. Domain RAG has five correct and complete answers out of six, compared with three for General RAG and one for No RAG. This direction agrees with the main experiments, but six answers per system do not support significance claims.

The sample supports error analysis and reviewer calibration, not an independent estimate of system accuracy. Only four answers include explicit citation IDs and can be assessed for evidence faithfulness. That measure does not evaluate uncited content and does not replace retrieval coverage. All proportions are descriptive statistics within this packet.

## Files

- `scorecard_reviewer1.csv`: first independent scorecard, unchanged after unblinding.
- `scorecard_reviewer2.csv`: second independent scorecard, unchanged after unblinding.
- `scorecard.csv`: final consensus scores.
- `unblind_key.json`: system key, opened after the independent scorecards were submitted.
