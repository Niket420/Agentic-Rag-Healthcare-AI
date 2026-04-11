from logging_config import get_logger


logger = get_logger(__name__)
logger.info("agents module initialized")



from llm import call_llm


def decompose_query(query):
    """
    Agent 1: Query decomposition
    """

    prompt = f"""
    You are a query planner for a retrieval system.

    Task:
    - If the question requires multiple pieces of information, break it into sub-queries.
    - If it is simple, return the original query.

    Rules:
    - Each sub-query should be standalone.
    - Keep sub-queries minimal and focused.
    - Do NOT over-split simple queries.

    Output format:
    Return sub-queries separated by "||"
    Return ONLY the queries, nothing else.

    Question:
    {query}
    """

    response = call_llm(prompt)

    sub_queries = response.split("||")
    return [q.strip() for q in sub_queries if q.strip()]


def reason_and_answer(query, context):
    context_text = "\n\n".join([
        f"[{c['metadata']['doc_id']}] {c['text']}"
        for c in context
    ])

    prompt = f"""
        You are answering using retrieved documents.

        STRICT RULES:
        - Use ONLY the provided context.
        - DO NOT use any prior knowledge.
        - If ANY part of the question is not found in the context, return:
        "Not Able To Find the answer"
        - DO NOT guess or assume anything.
        - Every statement MUST include correct [doc_id] from context.

        OUTPUT:
        Answer:
        <final answer with citations only>

        Question:
        {query}

        Context:
        {context_text}
        """

    return call_llm(prompt)


def critic_agent(query, answer, context):
    """
    Agent 3: Critic — validates answer against context
    """

    context_text = "\n\n".join([
        f"[{c['metadata']['doc_id']}] {c['text']}"
        for c in context
    ])

    prompt = f"""
    You are a strict evaluator.

    Given:
    Question: {query}

    Answer:
    {answer}

    Context:
    {context_text}

    Tasks:
    1. Check if all claims in the answer are supported by the context.
    2. Verify if citations (doc_id) are correct.
    3. Identify any hallucinations or unsupported claims.

    Output format:
    Verdict: PASS or FAIL

    Unsupported Claims:
    - ...

    Citation Errors:
    - ...

    """

    return call_llm(prompt)