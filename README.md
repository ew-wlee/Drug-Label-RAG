# Domain-Aware Retrieval for FDA Drug Label Question Answering

**MSBD 5018 · Group 18**

Chung Ho Man · Chang Juxiao · Tsang King Hoi · Li Zeyuan

This project studies whether preserving drug-label sections and combining dense and lexical retrieval improves question answering over FDA drug labels. It compares three conditions with the same generator: **No RAG**, **General RAG**, and **Domain RAG**. Two benchmarks measure complementary outcomes: FDARxBench evaluates evidence coverage, short answers, and refusal behavior; RxQA evaluates multiple-choice accuracy on an openFDA label subset.

[Final report](report/Group18_Report_Final.pdf) · [Presentation](presentation/Group18_Presentation_Final.pptx) · [FDARxBench results](results/) · [RxQA results](runs/step2-rxqa-20261107/)

## Method

| Condition | Pipeline |
|---|---|
| No RAG | Generate an answer directly from the question; RxQA also supplies all four answer options. |
| General RAG | Flatten each label, split it into fixed windows, retrieve with dense embeddings, and rerank the candidates. |
| Domain RAG | Preserve section boundaries, split long sections into windows, combine dense and BM25 rankings with reciprocal rank fusion (RRF), and rerank the candidates. |

Both retrieval pipelines use windows of at most **160 whitespace-separated words**, with **24 words of overlap**, and include the drug name in each chunk. The embedding model is `sentence-transformers/all-MiniLM-L6-v2`. Domain RAG combines the top 20 dense and top 20 lexical candidates using RRF with constant 60. Both pipelines use `cross-encoder/ms-marco-MiniLM-L6-v2` to rerank 10 candidates and supply up to five excerpts to the generator.

Retrieval queries contain only the question stem. For a given generator, all three conditions use the same decoding settings. The FDARxBench experiments also include chunking, lexical retrieval, and reranking ablations, described in the report.

## Datasets and evaluation

### FDARxBench

The pinned benchmark contains **17,207 questions** and **699 valid drug labels**. All 699 labels form the retrieval corpus. With seed 5018, the experiment samples 30 questions from each of the factual, multihop, and refusal categories. Retrieval metrics use the 60 answerable questions. The main 2B and 4B generation experiments use 10 questions per category: 20 answerable questions and 10 refusal questions. A separate 15-question subset is shared by the 2B, 4B, and 9B generators.

- **Recall@k:** proportion of reference passages with any word-position overlap with the top-k chunks.
- **Evidence80@k:** proportion of reference passages with at least 80% of their word positions covered collectively by the top-k chunks.
- **MRR@10:** reciprocal rank of the first evidence hit, or zero if there is no hit in the top 10.
- **Short-answer EM/F1:** normalized exact match and token overlap on answerable questions. Refusal behavior is reported separately.

### RxQA with openFDA

All **300 RxQA multiple-choice questions** are evaluated against a fixed **10,000-label subset** of a 262,909-record openFDA snapshot dated 6 November 2026. The subset contains 6,379 core records, 2,000 difficult candidates, and 1,621 deterministically sampled background records.

Corpus selection uses drug aliases from the question stem and all four options, plus FDARxBench label-set identifiers. It excludes the correct-option indicator. Exact aliases match in the stem for 296 questions and only in the options for four. These counts indicate candidate drug coverage; RxQA does not provide passage-level evidence annotations.

The answer key is stored separately from the generation prompts and is used only for scoring. Each of the two generators answers every question under all three conditions, producing **1,800 predictions**. Accuracy is reported overall and by difficulty; unparseable outputs count as incorrect. The saved run has zero unparseable outputs.

Paired 95% intervals are calculated from 5,000 stratified bootstrap samples with seed 5018, using question type for FDARxBench and difficulty for RxQA.

## Main results

### FDARxBench

| Metric | No RAG | General RAG | Domain RAG |
|---|---:|---:|---:|
| Recall@5, 60 answerable questions | — | 64.9% | 66.0% |
| Evidence80@5, 60 answerable questions | — | 52.5% | **64.3%** |
| Qwen3.5 2B short-answer F1, 20 answerable questions | 0.267 | 0.324 | 0.366 |
| Qwen3.5 4B short-answer F1, 20 answerable questions | 0.167 | 0.394 | 0.421 |

Domain RAG improves Evidence80@5 over General RAG by **11.9 percentage points** (paired 95% interval: **+4.8 to +20.0**). The short-answer F1 differences for both generators have intervals that include zero.

[Retrieval metrics](results/retrieval.json) · [Paired retrieval comparisons](results/retrieval_paired.json) · [Answer metrics and predictions](results/answers/)

### RxQA

| Generator | No RAG | General RAG | Domain RAG |
|---|---:|---:|---:|
| Qwen3.5 2B | 33.7% (101/300) | 42.3% (127/300) | **43.0% (129/300)** |
| Qwen3.5 4B | 40.7% (122/300) | 61.0% (183/300) | **62.3% (187/300)** |

Both retrieval conditions improve over No RAG, with paired accuracy intervals above zero. Domain RAG's additional gain over General RAG is **0.7 percentage points** for 2B (95% interval: −3.7 to +5.0) and **1.3 points** for 4B (−2.3 to +5.0). These additional gains remain uncertain.

[2B metrics](runs/step2-rxqa-20261107/qwen-2b.metrics.json) · [4B metrics](runs/step2-rxqa-20261107/qwen-4b.metrics.json) · [Paired comparisons](runs/step2-rxqa-20261107/paired-accuracy.json)

### Human evaluation and limitations

Two reviewers independently scored **18 anonymous answers to six FDARxBench questions**, then resolved disagreements after unblinding. Consensus scores identify five correct and complete answers for Domain RAG, three for General RAG, and one for No RAG, out of six per condition. This small sample supports error analysis and reviewer calibration, rather than a system-level accuracy estimate. Materials and original scorecards are available in [review/](review/README.md).

The RxQA corpus is enriched using the evaluation questions and options, so results describe this fixed subset rather than full-openFDA retrieval. Evidence coverage, answer overlap, option accuracy, and citation faithfulness measure different properties. Improved retrieval coverage does not by itself establish a corresponding improvement in answer correctness.

## Installation

Use **Python 3.12**. Model generation requires a running [Ollama](https://ollama.com/) server; retrieval also requires the dependencies in `requirements.txt` and the corresponding model downloads.

```sh
git clone https://github.com/ew-wlee/Drug-Label-RAG.git
cd Drug-Label-RAG
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell, then install the dependencies:

```sh
python -m pip install -r requirements.txt
ollama pull qwen3.5:2b
ollama pull qwen3.5:4b
ollama serve
```

Run `ollama serve` in a separate terminal if the server is not already running. The saved RxQA experiment used Ollama 0.40.14, with MXFP8 for 2B and NVFP4 for 4B. Exact model details are recorded in the [model manifest](runs/step2-rxqa-20261107/model-manifest.json). The commands below run from the repository root; multiline examples use macOS/Linux shell syntax.

## Running the project

### RxQA generation

The repository includes frozen prompts containing the retrieved excerpts, so this path does not require rebuilding an index or downloading the raw openFDA archives. Write new predictions to a separate output directory:

```sh
python openfda_rxqa.py evaluate \
  --input runs/step1-coverage-20261106-r2/rxqa_prompts.jsonl \
  --answer-key runs/step1-coverage-20261106-r2/rxqa_answer_key.json \
  --model qwen3.5:2b --out runs/rxqa-example/qwen-2b.jsonl

python openfda_rxqa.py evaluate \
  --input runs/step1-coverage-20261106-r2/rxqa_prompts.jsonl \
  --answer-key runs/step1-coverage-20261106-r2/rxqa_answer_key.json \
  --model qwen3.5:4b --out runs/rxqa-example/qwen-4b.jsonl
```

Use `--url` for a custom Ollama endpoint. An interrupted run can resume from the same prediction file when the model and prompts are unchanged. Use a new output path when changing either.

### FDARxBench retrieval and generation

Download the benchmark at the revision used by the project, retaining its license:

```sh
git clone https://github.com/xiongbetty/FDARxBench.git
git -C FDARxBench checkout 019785d2802c4ceec583e4d4b82b902d7a8f9910

python experiment.py --data FDARxBench/data --out runs/dense
python experiment.py --data FDARxBench/data --out runs/rerank \
  --from-retrieval runs/dense --reranker cross-encoder/ms-marco-MiniLM-L6-v2

python answer.py runs/rerank/retrieval.jsonl runs/qwen-2b/predictions.jsonl \
  --model qwen3.5:2b --systems no_rag general_rerank domain_rerank --per-task 10
python answer.py runs/rerank/retrieval.jsonl runs/qwen-4b/predictions.jsonl \
  --model qwen3.5:4b --systems no_rag general_rerank domain_rerank --per-task 10
python compare.py runs/rerank/retrieval.jsonl general_rerank domain_rerank
```

### Building the openFDA retrieval inputs

Raw openFDA ZIP archives and large indexes are excluded from the repository and submission ZIP. The existing [data bundle](https://hkustconnect-my.sharepoint.com/:f:/r/personal/zlioe_connect_ust_hk/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fzlioe%5Fconnect%5Fust%5Fhk%2FDocuments%2FMSBD5018%2DGroupProject&share=cgrEwqUfjGtVRbXLvs3HMmwtEgUBztFNxtQ4dbos%2DffhxWKkmA) provides the large files separately; access depends on its sharing permissions. Place the 14 snapshot archives in `data/openfda/`. The [source manifest](runs/step1-coverage-20261106-r2/source_manifest.json) records the archive names and SHA-256 hashes for the snapshot used in the experiment. A current openFDA download may differ from this snapshot.

To build a new index and prompts using the frozen label selection:

```sh
python openfda_rxqa.py index --zip data/openfda/drug-label-*.json.zip \
  --selected-labels runs/step1-coverage-20261106-r2/subset_manifest.json \
  --out runs/openfda-example/index --encode-batch-size 32 \
  --max-chunks 900000 --max-index-bytes 12884901888
python openfda_rxqa.py prepare --index runs/openfda-example/index \
  --csv rxqa/rxqa_openfda.csv --out runs/openfda-example/rxqa_prompts.jsonl \
  --block-size 8192
```

Add `--device mps` to the index and prepare commands for Apple Silicon acceleration. Preserve the archived experiment directories and write new outputs to separate directories. The frozen selection settings are in [configs/step1_main.json](configs/step1_main.json).

## Repository contents

| Path | Contents |
|---|---|
| `experiment.py`, `answer.py`, `compare.py` | FDARxBench retrieval, generation, scoring, and paired comparisons. |
| `select_subset.py`, `openfda_rxqa.py` | openFDA subset selection, indexing, prompt preparation, and multiple-choice evaluation. |
| `configs/` | Experiment configuration. |
| `rxqa/` | The 300-question RxQA openFDA CSV. |
| `data/openfda/` | Source metadata; raw snapshot archives are distributed separately. |
| `runs/step1-coverage-20261106-r2/` | Frozen selection, prompts, answer key, and manifests. |
| `runs/step2-rxqa-20261107/` | Main RxQA predictions, metrics, and runtime/model records. |
| `results/` | FDARxBench results and supplementary experiment outputs. |
| `review/` | Blind-evaluation instructions, anonymous answers, independent scorecards, and consensus results. |
| `scripts/`, `tests/` | Existing result-summary and data-validation utilities, and unit tests. |
| `report/`, `presentation/` | Final report, LaTeX sources, and presentation slides. |

The submission ZIP contains the versioned code, documentation, configuration, results, and report materials. Local environments, caches, Git history, raw openFDA archives, and large indexes are excluded.

## Data and model sources

- [FDARxBench](https://github.com/xiongbetty/FDARxBench)
- [RxQA](https://github.com/google-health/rxqa)
- [openFDA Drug Labeling](https://open.fda.gov/apis/drug/label/)
- [MiniLM embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [MiniLM reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
- [Qwen3.5 on Ollama](https://ollama.com/library/qwen3.5)

References and further experimental details are included in the [final report](report/Group18_Report_Final.pdf).
