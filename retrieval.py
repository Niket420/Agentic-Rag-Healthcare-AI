import numpy as np
from sentence_transformers import SentenceTransformer
from logging_config import get_logger

logger = get_logger(__name__)
model = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve_data(query, index, id_to_doc, k=5):
    try:
        # handle empty query
        if not query or not query.strip():
            logger.warning("Empty query received")
            return []

        q_emb = model.encode([query])
        D, I = index.search(np.array(q_emb), k)

        results = []
        for idx in I[0]:
            if idx == -1:
                continue  
            if idx in id_to_doc:
                results.append(id_to_doc[idx])

        logger.info("Retrieved %d documents for query", len(results))
        return results

    except Exception:
        logger.exception("Retrieval failed")
        raise