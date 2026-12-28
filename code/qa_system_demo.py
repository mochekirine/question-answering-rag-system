"""
Topic 9: Local RAG Question Answering System (No API Key Required)
Students: Chekirine Mohamed Cherif / Chouireb Akram Abdelkrim
Extracted automatically from the .ipynb notebook (same code, cell by cell).

Indexes .docx/.pdf/.txt/.md documents provided by the user at runtime (docs/ folder or a thesis .docx in Colab); falls back to a small embedded default corpus when no document is found. Uses the open-source Qwen2.5-3B-Instruct model downloaded from the Hugging Face Hub at run time (no API key), with an extractive fallback.

Run as a script end-to-end. First run downloads the Qwen2.5-3B-Instruct weights (~6 GB) unless use_llm is disabled.
"""


# ====================================================================
# Notebook code cell 1
# ====================================================================
# Run this cell once in Google Colab to install required libraries
# pip install (run once; in the notebook this is the '!pip install' line)
# !pip install -q python-docx pypdf transformers accelerate torch


# ====================================================================
# Notebook code cell 2
# ====================================================================
import math
import re
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# 1. Multilingual Text Normalization & Stop Words (Arabic + English)
# ---------------------------------------------------------------------------
ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "with", "by", "as", "that", "this", "it",
    "how", "what", "why", "when", "does", "do", "can", "into", "from",
    "في", "من", "علي", "الي", "عن", "مع", "او", "و", "ثم", "ما", "هل",
    "كيف", "لماذا", "متي", "اين", "ان", "انها", "انه", "التي", "الذي",
    "الذين", "هذا", "هذه", "ذلك", "تلك", "هو", "هي", "هم", "كان", "كانت",
    "يكون", "تكون", "قد", "لقد", "لا", "لم", "لن", "كل", "بعض", "غير",
    "بين", "حتي", "اذ", "اذا", "كما", "حيث", "اي", "بان", "فيما",
}

def normalize_arabic(text: str) -> str:
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[أإآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text

def tokenize(text: str) -> List[str]:
    norm = normalize_arabic(text.lower())
    tokens = re.findall(r"[a-z0-9_\u0600-\u06FF]+", norm)
    return [t for t in tokens if len(t) > 1 and t not in STOP_WORDS]


# ====================================================================
# Notebook code cell 4
# ====================================================================
def chunk_paragraphs(paragraphs: List[str], source_name: str, max_words: int = 180) -> List[Dict[str, str]]:
    chunks: List[Dict[str, str]] = []
    buffer: List[str] = []
    word_count = 0

    for para in paragraphs:
        clean = " ".join(para.split())
        if not clean:
            continue
        w = len(clean.split())
        if word_count + w > max_words and buffer:
            chunk_id = f"{source_name}#chunk-{len(chunks) + 1}"
            chunks.append({"id": chunk_id, "title": source_name, "text": " ".join(buffer)})
            buffer = [buffer[-1]] if len(buffer[-1].split()) < 40 else []
            word_count = sum(len(x.split()) for x in buffer)
        buffer.append(clean)
        word_count += w

    if buffer:
        chunk_id = f"{source_name}#chunk-{len(chunks) + 1}"
        chunks.append({"id": chunk_id, "title": source_name, "text": " ".join(buffer)})
    return chunks

def load_file(file_path: Path) -> List[Dict[str, str]]:
    ext = file_path.suffix.lower()
    paragraphs: List[str] = []
    if ext == ".docx":
        from docx import Document
        doc = Document(str(file_path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    elif ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(file_path))
        for page in reader.pages:
            txt = page.extract_text() or ""
            paragraphs.extend([line for line in txt.splitlines() if line.strip()])
    elif ext in {".txt", ".md"}:
        txt = file_path.read_text(encoding="utf-8", errors="ignore")
        paragraphs = [p for p in txt.split("\n\n") if p.strip()]
    return chunk_paragraphs(paragraphs, file_path.name)

def load_corpus(target_path: str = "docs") -> List[Dict[str, str]]:
    path = Path(target_path)
    if path.is_file():
        return load_file(path)
    corpus: List[Dict[str, str]] = []
    if path.is_dir():
        for f in sorted(path.iterdir()):
            if f.is_file() and f.suffix.lower() in {".docx", ".pdf", ".txt", ".md"}:
                corpus.extend(load_file(f))
    return corpus

DEFAULT_CORPUS: List[Dict[str, str]] = [
    {
        "id": "Doc-1",
        "title": "Okapi BM25 Retrieval",
        "text": "Okapi BM25 improves upon TF-IDF using term saturation k1 (1.2-2.0) and length normalization b (0.75).",
    },
    {
        "id": "Doc-2",
        "title": "Retrieval-Augmented Generation (RAG)",
        "text": "RAG retrieves top-K passages with BM25 or DPR and passes them to a generative LLM to produce grounded answers with citations.",
    },
]

TARGET_PATH = "الأطروحة_بعد_المراجعة_العلمية.docx"
if not Path(TARGET_PATH).exists() and Path("user_uploaded_files/ttl=63d/user_uploaded/الأطروحة_بعد_المراجعة_العلمية.docx").exists():
    TARGET_PATH = "user_uploaded_files/ttl=63d/user_uploaded/الأطروحة_بعد_المراجعة_العلمية.docx"

CORPUS = load_corpus(TARGET_PATH)
if not CORPUS:
    print("External file not found; falling back to DEFAULT_CORPUS.")
    CORPUS = DEFAULT_CORPUS
else:
    print(f"Indexed {len(CORPUS)} chunks from '{TARGET_PATH}'.")


# ====================================================================
# Notebook code cell 6
# ====================================================================
class OkapiBM25Retriever:
    def __init__(self, documents: List[Dict[str, str]], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(doc["text"]) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.N = len(documents)

        self.df: Counter = Counter()
        for tokens in self.doc_tokens:
            for term in set(tokens):
                self.df[term] += 1

    def _idf(self, term: str) -> float:
        n_q = self.df.get(term, 0)
        return math.log(((self.N - n_q + 0.5) / (n_q + 0.5)) + 1.0)

    def retrieve(self, query: str, top_k: int = 4) -> List[Tuple[Dict[str, str], float]]:
        q_tokens = tokenize(query)
        scores: List[Tuple[Dict[str, str], float]] = []
        for idx, doc in enumerate(self.documents):
            tf_map = Counter(self.doc_tokens[idx])
            dl = max(self.doc_lengths[idx], 1)
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf > 0:
                    idf = self._idf(term)
                    num = tf * (self.k1 + 1.0)
                    den = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                    score += idf * (num / den)
            scores.append((doc, round(score, 4)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class LocalRAGGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-3B-Instruct", use_llm: bool = True):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        if use_llm:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                print(f"Loading open-source LLM '{model_name}'...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name, torch_dtype="auto", device_map="auto"
                )
                print("LLM loaded successfully!")
            except Exception as exc:
                print(f"Could not load local LLM ({exc}); using multi-sentence fallback.")

    def generate_answer(self, question: str, retrieved_docs: List[Tuple[Dict[str, str], float]]) -> Dict[str, str]:
        if self.model is not None and self.tokenizer is not None:
            context_blocks = "\n\n".join(
                f"[{doc['id']}]\n{doc['text']}" for doc, score in retrieved_docs if score > 0
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "أنت مساعد أكاديمي دقيق. أجب عن السؤال بالاعتماد فقط على المقاطع المرجعية المرفقة، "
                        "بأسلوب واضح ومرتب، مع ذكر رقم المقطع مثل [chunk-12] عند الاستشهاد. "
                        "إذا لم تجد الإجابة في المقاطع المرفقة، اذكر ذلك بوضوح دون اختلاق."
                    ),
                },
                {
                    "role": "user",
                    "content": f"المقاطع المرجعية:\n{context_blocks}\n\nالسؤال: {question}",
                },
            ]
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(
                **inputs, max_new_tokens=350, temperature=0.2, do_sample=True, top_p=0.9
            )
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            answer_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            return {"answer": answer_text, "mode": f"Generative RAG ({self.model_name})"}

        q_tokens = set(tokenize(question))
        scored_sentences: List[Tuple[int, str, str]] = []
        for doc, _ in retrieved_docs:
            for sent in re.split(r"(?<=[.!؟\n])\s+", doc["text"].strip()):
                overlap = len(q_tokens & set(tokenize(sent)))
                if overlap > 0:
                    scored_sentences.append((overlap, doc["id"], sent))
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top_sents = scored_sentences[:3] or [(0, retrieved_docs[0][0]["id"], retrieved_docs[0][0]["text"][:300])]
        summary = "\n  - ".join(f"[{cid}] {s}" for _, cid, s in top_sents)
        return {"answer": f"\n  - {summary}", "mode": "Multi-Sentence Extractive Fallback"}


class LocalRAGSystem:
    def __init__(self, corpus: List[Dict[str, str]], model_name: str = "Qwen/Qwen2.5-3B-Instruct", use_llm: bool = True):
        self.retriever = OkapiBM25Retriever(corpus)
        self.generator = LocalRAGGenerator(model_name=model_name, use_llm=use_llm)

    def answer(self, question: str, top_k: int = 4) -> None:
        print(f"Question: {question}")
        print("-" * 65)
        ranked_docs = self.retriever.retrieve(question, top_k=top_k)
        if not ranked_docs or ranked_docs[0][1] <= 0.0:
            print("Result: Insufficient evidence found in the loaded documents.\n")
            return
        print("Top Retrieved Chunks (Okapi BM25):")
        for rank, (doc, score) in enumerate(ranked_docs, start=1):
            print(f"  [{rank}] {doc['id']} -> BM25 = {score}")
        result = self.generator.generate_answer(question, ranked_docs)
        print(f"\nGenerated Answer:\n{result['answer']}")
        print(f"\nMode: {result['mode']}\n")


# ====================================================================
# Notebook code cell 8
# ====================================================================
rag_system = LocalRAGSystem(CORPUS, model_name="Qwen/Qwen2.5-3B-Instruct", use_llm=True)

sample_questions = [
    "ما المقصود بعوارض تنفيذ الأحكام القضائية الإدارية؟",
    "ما هي شروط الغرامة التهديدية؟",
]

for q in sample_questions:
    rag_system.answer(q)


# ====================================================================
# Notebook code cell 10
# ====================================================================
my_question = "ما هي ضمانات تنفيذ الأحكام القضائية الإدارية؟"
rag_system.answer(my_question)
