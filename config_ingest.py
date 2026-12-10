import time
from functools import wraps
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "PDF"          # المجلد الذي فيه الملفات (PDF, DOCX, TXT)
DATA_DIR.mkdir(exist_ok=True)
INDEX_DIR = BASE_DIR / "faiss_index" # مكان حفظ الفهرس
INDEX_DIR.mkdir(exist_ok=True)

# نموذج Embeddings
EMB_MODEL = "BAAI/bge-m3"     # غيّره لنموذج أقوى مثل "BAAI/bge-m3"
LLM_MODEL = "qwen3.5:2b"
CHUNK_SIZE = 500     # حجم المقطع بالحروف
CHUNK_OVERLAP = 100  # تداخل بين المقاطع
TOP_K = 2
MIN_SCORE = 0.35
MAX_SENTENCES = 2
SENT_MIN_SCORE = 0.4
MAX_TURNS = 3
 
NOT_FOUND = "I don't know based on the provided documents."
NO_ANSWER_PHRASES = (
    NOT_FOUND.lower(),
    "do not contain",
    "don't know",
    "not mentioned",
    "no information",
    "لا أعلم",
    "غير مذكور",
)



def timed(label=None):
    """ديكوريتر يطبع مدة تنفيذ الدالة في الطرفية."""
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                dt = time.perf_counter() - t0
                print(f"[TIME] {label or fn.__name__}: {dt:.2f}s", flush=True)
        return wrapper
    return deco
