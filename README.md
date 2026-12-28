# Topic 9 — Question Answering (QA): Theory, Algorithms & Local RAG Demo

**Students:** CHEKIRINE Mohamed Cherif · CHOUIREB Akram Abdelkrim

This repository contains one complete project exported as a single unit:

- `presentation/` — *Topic 9: Question Answering (QA) — Theory, Algorithms & Demo* (HTML):
  formalising QA as $P(a \mid q, C)$, retriever + reader decomposition, TF-IDF → Okapi BM25,
  BERT span prediction, DPR / reciprocal rank fusion / RAG marginalisation, a real-time BM25
  retriever & span extractor, the Python/Colab demo, and QA evaluation (retrieval, accuracy, faithfulness).
- `code/` — *Local RAG Question Answering System* notebook (`.ipynb` + extracted `.py`):
  Arabic/English normalisation, a document loader/chunker (`.docx` / `.pdf` / `.txt` / `.md`),
  an Okapi BM25 retriever (top-4 chunks), and a generative reader based on the open-source
  `Qwen/Qwen2.5-3B-Instruct` model (no API key required), with an extractive multi-sentence fallback.
- `report/` — code/presentation report written in LaTeX (`.tex` source + compiled `.pdf`), with references.

## How to run the demo

Open `code/qa_system_demo.ipynb` in Google Colab (T4 GPU recommended) and run all cells.
Place your documents in a `docs/` folder (or set `TARGET_PATH` to a `.docx`/`.pdf` file);
if none is found, the notebook falls back to a small embedded default corpus.
The first run downloads the Qwen2.5-3B-Instruct weights from the Hugging Face Hub.
For CPU-only runs, switch `model_name` to `Qwen/Qwen2.5-1.5B-Instruct` or set `use_llm=False`.
