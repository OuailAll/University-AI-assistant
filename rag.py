import json
import re

import faiss
import ollama
from sentence_transformers import SentenceTransformer

from config_ingest import *


def extract_relevant_sentences(
    model,
    q_vec,
    text: str,
    max_sentences: int = MAX_SENTENCES,
    sent_min_score: float = SENT_MIN_SCORE,)-> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+|\n+", text)]
    sentences = [s for s in sentences if len(s) > 10]

    if not sentences or len(sentences) <= max_sentences:
        return text.strip()

    s_vecs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
    scores = s_vecs @ q_vec

    ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    selected = [i for i in ranked[:max_sentences] if scores[i] >= sent_min_score]
    if not selected:
        selected = [ranked[0]]

    selected.sort()
    return " ... ".join(sentences[i] for i in selected)


def semantic_search(
    collection,
    query: str,
    n_results: int = TOP_K,
    min_score: float = MIN_SCORE,):
    model = collection["EMB_MODEL"]
    query_embedding = model.encode([query], normalize_embeddings=True, show_progress_bar=False).astype("float32")
    q_vec = query_embedding[0]

    scores, indices = collection["index"].search(query_embedding, n_results)
    chunks = collection["chunks"]

    documents = [[]]
    metadatas = [[]]
    for position, index in enumerate(indices[0]):
        if index < 0 or index >= len(chunks):
            continue

        score = float(scores[0][position])
        if score < min_score:
            continue

        chunk = chunks[int(index)]
        focused_text = extract_relevant_sentences(model, q_vec, chunk["text"])

        documents[0].append(focused_text)
        metadatas[0].append(
            {
                "source": chunk.get("source", "?"),
                "page": chunk.get("page", "?"),
                "chunk": chunk.get("chunk", "?"),
                "score": round(score, 3),
            }
        )

    return {"documents": documents, "metadatas": metadatas}


def load_collection():
    index_path = INDEX_DIR / "faiss.index"
    chunks_path = INDEX_DIR / "chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            "ملفات الفهرس غير موجودة. شغّل `python ingest.py` أولاً."
        )

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.loads(f.read())

    return {
        "index": faiss.read_index(str(index_path)),
        "chunks": chunks,
        "EMB_MODEL": SentenceTransformer(EMB_MODEL),
    }


def get_context_with_sources(results):
    if not results or not results.get("documents") or not results["documents"][0]:
        return "", []

    context = "\n\n".join(results["documents"][0])

    sources = []
    seen = set()
    for meta in results.get("metadatas", [[]])[0]:
        src = meta.get("source", "?")
        page = meta.get("page", "?")
        chk = meta.get("chunk", "?")

        if page != "?":
            label = f"{src} (p.{page}, chunk {chk})"
        else:
            label = f"{src} (chunk {chk})"

        if label not in seen:
            seen.add(label)
            sources.append(label)

    return context, sources


def ask(collection, query: str, n_results: int = TOP_K):
    results = semantic_search(collection, query, n_results=n_results)
    context, sources = get_context_with_sources(results)

    print("=== CONTEXT ===")
    print(context or "[No matching text found]")

    print("\n=== SOURCES ===")
    if sources:
        for i, src in enumerate(sources, 1):
            print(f"[{i}] {src}")
    else:
        print("[No sources]")

    return context, sources



SYSTEM_PROMPT = f"""You are a strict document-only university assistant.
Answer ONLY using facts that are EXPLICITLY stated in the provided CONTEXT.

STRICT RULES:
1. Do NOT infer, deduce, calculate, extrapolate, or apply rules to new examples or scenarios not explicitly present in the CONTEXT.
2. If the question describes a scenario, example, or entities not directly mentioned in the CONTEXT — or if the exact answer is not explicitly written in the CONTEXT — reply ONLY with:
"{NOT_FOUND}"
3. Never use outside knowledge and never guess or fill in gaps.
4. Answer in the same language as the question (Arabic, French, or English).
5. Cite the sources you used like [1], [2].
"""


def build_messages(context: str, question: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"},
    ]


def rag_answer(collection, query: str, n_results: int = TOP_K,history=None):
    search_query = rewrite_question(query, history)
    print("ORIGINAL :", query)
    print("REWRITTEN:", search_query)
    results = semantic_search(collection, search_query, n_results)
    context, sources = get_context_with_sources(results)
    if not sources:
            return NOT_FOUND, []
    messages = build_messages(context, search_query)
    messages = add_history(messages, history)
    response = ollama.chat(
        model=LLM_MODEL,
        messages=messages,
        think=False,
        options={"temperature": 0.2},
    
    )

    raw = response["message"]["content"]
    answer = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    if not answer or any(p in answer.lower() for p in NO_ANSWER_PHRASES):
        return NOT_FOUND, []
    print("=== ANSWER ===")
    print(answer or NOT_FOUND)

    print("\n=== SOURCES ===")
    print(type(sources), sources[:1])
    if sources:
        for i, src in enumerate(sources, 1):
            print(f"[{i}] {src}")
    else:
        print("[No sources]")

    return (answer or NOT_FOUND), sources


def add_history(messages, history, max_turns=MAX_TURNS):
    recent = [
        {"role": m["role"], "content": m["content"]}
        for m in (history or [])[-(max_turns * 2):]
    ]
    return messages[:1] + recent + messages[1:]

def rewrite_question(question,history,max_turns=MAX_TURNS):
    print("HISTORY:", history)
    if not history:
        return question
    
    recent = history[-(max_turns*2):]
    conversation = "\n".join(
        f"{m['role']}: {m['content'][:300]}" for m in recent
    )
    prompt =f"""Rewrite the user's latest question into a standalone search query for document retrieval.

    Rules:
    - If the latest question depends on the conversation history (e.g. uses pronouns like "it", "this", "that", "they", or refers to an earlier topic), rewrite it to include the needed context from the history.
    - If the latest question is a NEW topic or is already clear on its own, return the latest question UNCHANGED. Do NOT mix in topics from earlier turns.
    - Do NOT answer the question.
    - Keep the same language as the latest question.
    - Output ONLY the final standalone question, with no prefix, quotes, or explanation.

    Conversation history:
    {conversation}

    Latest question:
    {question}

    Standalone question:"""
  
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0},
    )
    rewritten = response["message"]["content"].strip().strip('"').strip("'")

    if not rewritten or len(rewritten) > 3 * len(question) + 100:
        return question
    return rewritten
    

class RAG:
    def __init__(self):
        self.collection = load_collection()

    def answer(self, question: str,history=None, n_results: int = TOP_K):
        return rag_answer(self.collection, question, n_results,history)


if __name__ == "__main__":
    collection = load_collection()
    query = input("السؤال: ").strip()
    if query:
        rag_answer(collection, query)
