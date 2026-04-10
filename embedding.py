import faiss
import numpy as np
from logging_config import get_logger


logger = get_logger(__name__)


def embedding_text(chunks,model):
    """
    chunks: list of dicts
    [{"text": "...", "metadata": {...}}, ...]
    """

    try:
        texts = [c["text"] for c in chunks]
        embeddings = model.encode(texts)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(np.array(embeddings))

        # mapping index -> chunk
        id_to_doc = {i: chunks[i] for i in range(len(chunks))}
        logger.info("Built FAISS index with %d vectors of dimension %d", len(chunks), dim)
        return index, id_to_doc
    except Exception:
        logger.exception("Failed while creating embeddings/index")
        raise