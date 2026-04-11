from llm import call_llm
from logging_config import get_logger
from retrieval import retrieve_data
from agents import decompose_query, reason_and_answer, critic_agent
import os
import json



logger = get_logger(__name__)

def load_data(folder_path):
    docs = []

    for file in os.listdir(folder_path):
        if file.endswith(".json"):
            file_path = os.path.join(folder_path, file)
            try:
                with open(file_path, "r") as f:
                    docs.append(json.load(f))
            except (json.JSONDecodeError, OSError):
                logger.exception("Failed to read JSON file: %s", file_path)

    logger.info("Loaded %d documents from %s", len(docs), folder_path)
    return docs



def chunk_text(text, size=150, overlap=30):
    words = text.split()
    chunks = []

    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i+size])
        chunks.append(chunk)

    return chunks



def prepare_chunks(docs):
    """
    Covert does into chunks with metadata
    """
    all_chunks = []

    for doc in docs:
        chunks = chunk_text(doc["content"])

        for c in chunks:
            all_chunks.append({
                "text": c,
                "metadata": {
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "source": doc["source"]
                }
            })

    logger.info("Prepared %d chunks", len(all_chunks))
    return all_chunks


def is_followup(query):
    pronouns = ["it", "this", "that", "they", "them", "those"]
    return any(p in query.lower().split() for p in pronouns) or len(query.split()) < 5


def is_complex(query):
    keywords = ["and", "compare", "difference", "vs", "versus"]
    return any(k in query.lower() for k in keywords)



def rewrite_query(query, history):
    if not history or not is_followup(query):
        return query

    context = ""
    for h in history[-2:]:
        context += f"User: {h['user']}\nAssistant: {h['assistant']}\n"

    prompt = f"""
    Conversation:
    {context}

    Current Question:
    {query}

    Rewrite the question into a clear standalone query.

    IMPORTANT:
    - Preserve original meaning
    - Keep it concise
    - Return ONLY the rewritten query
    """

    return call_llm(prompt).strip()


def normalize_query(query):
    """
    Convert user query into retrieval-friendly query
    """

    prompt = f"""
    Convert the question into a search-friendly query.

    Rules:
    - Use keywords likely to appear in documents
    - Replace vague words with specific ones
    - Keep it concise
    - DO NOT explain

    Question:
    {query}
    """

    return call_llm(prompt).strip()



def run_pipeline(query, index, id_to_doc, history=None):

    # -----------------------
    # STEP 0: Normalize query (NEW)
    # -----------------------
    query = normalize_query(query)

    # -----------------------
    # STEP 1: Rewrite (if needed)
    # -----------------------
    if history and is_followup(query):
        query = rewrite_query(query, history)

    # -----------------------
    # STEP 2: Decompose (if needed)
    # -----------------------
    if is_complex(query):
        sub_queries = decompose_query(query)
        sub_queries = sub_queries[:3]
    else:
        sub_queries = [query]

    # -----------------------
    # STEP 3: Retrieve
    # -----------------------
    all_results = []
    for sq in sub_queries:

        # dynamic k boost
        k = 5
        if "chatrwd" in sq.lower():
            k = 8

        results = retrieve_data(sq, index, id_to_doc, k=k)
        all_results.extend(results)

    # -----------------------
    # STEP 4: Deduplicate
    # -----------------------
    seen = set()
    final_context = []

    for r in all_results:
        key = (r["metadata"]["doc_id"], r["text"])
        if key not in seen:
            seen.add(key)
            final_context.append(r)

    final_context = final_context[:7]

    # -----------------------
    # STEP 5: No retrieval fallback
    # -----------------------
    if len(final_context) == 0:
        return (
            "I cannot answer this question because no relevant documents were retrieved.",
            "Verdict: FAIL\nReason: No supporting documents found.",
            []
        )

    # -----------------------
    # STEP 6: Answer + Critic
    # -----------------------
    answer = reason_and_answer(query, final_context)
    critic_feedback = critic_agent(query, answer, final_context)

    return answer, critic_feedback, final_context