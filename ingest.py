import json
import os
import re

import faiss
import pymupdf
from sentence_transformers import SentenceTransformer

from config_ingest import *

def read_document(file_path: str) -> list[tuple[int, str]]:
    with pymupdf.open(file_path) as doc:
        return [
            (num, re.sub(r"\s+", " ", page.get_text()).strip())
            for num, page in enumerate(doc, start=1)
        ]
def split_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.replace("\n", " ").strip()

    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or chunk_overlap")

    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - chunk_overlap

    return chunks
@timed("process_document")
def process_document(file_path: str):
    try:
        file_name = os.path.basename(file_path)

        chunks = []
        pages = []

        for page_num, text in read_document(file_path):
            for c in split_text(text):
                chunks.append(c)
                pages.append(page_num)

        metadatas = [
            {"source": file_name, "page": pages[i], "chunk": i}
            for i in range(len(chunks))
        ]

        ids = [
            f"{file_name}_chunk_{i}"
            for i in range(len(chunks))
        ]

        return ids, chunks, metadatas

    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return [], [], []
@timed("indexing")
def build_index(chunks, metadatas):
    model = SentenceTransformer(EMB_MODEL)

    emb = model.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb.astype("float32"))

    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))

    data = [
        {"text": c, **m}
        for c, m in zip(chunks, metadatas)
    ]

    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8"
    )

    print("index saved")
def build_all_index():
    files = sorted(DATA_DIR.rglob("*.pdf"))

    if not files:
        raise SystemExit(f"لا توجد ملفات PDF في {DATA_DIR}/")

    all_chunks = []
    all_metas = []

    for file_path in files:
        _, chunks, metadatas = process_document(str(file_path))

       

        all_chunks.extend(chunks)
        all_metas.extend(metadatas)

    if not all_chunks:
        raise SystemExit("لم يُستخرج أي نص من ملفات PDF.")

    build_index(all_chunks, all_metas)
if __name__ == "__main__":
    build_all_index()