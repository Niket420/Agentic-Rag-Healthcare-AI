import os
import json
from sentence_transformers import SentenceTransformer
from embedding import embedding_text
from logging_config import get_logger
from retrieval import retrieve_data
from llm import call_llm
from utils import load_data, prepare_chunks
from utils import run_pipeline
from logging_config import get_logger


logger = get_logger(__name__)





if __name__ == "__main__":
    try:
        data_folder_path = "data"
        query = "What percentage of healthcare organisations had implemented domain-specific AI tools as of 2025, and how does this compare to the broader enterprise market?"

        docs = load_data(data_folder_path)
        chunks = prepare_chunks(docs)
        logger.info("Total chunks: %d", len(chunks))

        # Build index
        model = SentenceTransformer("all-MiniLM-L6-v2")
        index, id_to_doc = embedding_text(chunks, model)
        logger.info("Index built successfully")

        # Run agentic pipeline
        answer, critic_feedback, context = run_pipeline(query, index, id_to_doc)

        print("\nANSWER:\n", answer)
        print("\nCRITIC:\n", critic_feedback)

    except Exception:
        logger.exception("Fatal error while running main pipeline")
        raise