import numpy as np
from sentence_transformers import SentenceTransformer
from logging_config import get_logger

logger = get_logger(__name__)
model = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve_data(query, index, id_to_doc, k=5):
    try:
        if not query.strip():
            return []

        q_emb = model.encode([query])
        D, I = index.search(np.array(q_emb), k)

        results = []
        for idx in I[0]:
            if idx == -1:
                continue
            if idx in id_to_doc:
                results.append(id_to_doc[idx])

        # 🔥 RERANK (important)
        texts = [r["text"] for r in results]
        doc_embs = model.encode(texts)

        scores = (doc_embs @ q_emb.T).flatten()

        ranked = [r for _, r in sorted(zip(scores, results), reverse=True)]

        return ranked

    except Exception:
        logger.exception("Retrieval failed")
        raise