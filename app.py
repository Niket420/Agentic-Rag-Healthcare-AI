import streamlit as st
from sentence_transformers import SentenceTransformer
from embedding import embedding_text
from utils import run_pipeline, load_data, prepare_chunks

# -----------------------
# BUILD INDEX (RAM, cached)
# -----------------------
@st.cache_resource
def init_system():
    data_folder_path = "data"

    docs = load_data(data_folder_path)
    chunks = prepare_chunks(docs)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    index, id_to_doc = embedding_text(chunks, model)

    return index, id_to_doc


index, id_to_doc = init_system()

# -----------------------
# SESSION STATE
# -----------------------
if "conversations" not in st.session_state:
    st.session_state.conversations = {}

if "current_chat" not in st.session_state:
    st.session_state.current_chat = None

if "last_response" not in st.session_state:
    st.session_state.last_response = None

# -----------------------
# SIDEBAR
# -----------------------
st.sidebar.title("Chats History")

# New Chat
if st.sidebar.button("➕ New Chat"):
    chat_id = f"chat_{len(st.session_state.conversations) + 1}"
    st.session_state.conversations[chat_id] = []
    st.session_state.current_chat = chat_id

# Existing Chats
for chat_id in st.session_state.conversations:
    if st.sidebar.button(chat_id):
        st.session_state.current_chat = chat_id

# -----------------------
# NO CHAT SELECTED
# -----------------------
if st.session_state.current_chat is None:
    st.title("🧠 Agentic RAG — Healthcare AI")
    st.info("👈 Create or select a chat from the sidebar")
    st.stop()

# -----------------------
# CURRENT CHAT
# -----------------------
chat_history = st.session_state.conversations[st.session_state.current_chat]

# -----------------------
# UI
# -----------------------
st.title("🧠 Agentic RAG — Healthcare AI")

query = st.chat_input("Ask a question...")

if query:
    # ✅ Let pipeline handle rewrite + decomposition
    answer, critic_feedback, context = run_pipeline(
        query, index, id_to_doc, history=chat_history
    )

    # Save chat
    chat_history.append({
        "user": query,
        "assistant": answer
    })

    # Save latest response
    st.session_state.last_response = {
        "answer": answer,
        "critic": critic_feedback,
        "context": context
    }

# -----------------------
# DISPLAY CHAT
# -----------------------
for chat in chat_history:
    with st.chat_message("user"):
        st.write(chat["user"])

    with st.chat_message("assistant"):
        st.write(chat["assistant"])

# -----------------------
# DETAILS PANEL
# -----------------------
if st.session_state.last_response:

    st.subheader("🔍 Other Detail")

    # Chain of Thought
    with st.expander("🧠 Chain of Thought"):
        st.write(st.session_state.last_response["answer"])

    # Sources
    with st.expander("📚 Sources"):
        for c in st.session_state.last_response["context"]:
            meta = c["metadata"]
            st.markdown(f"**{meta['doc_id']} — {meta['title']}**")
            st.markdown(f"[Open Source]({meta['source']})")
            st.write("---")

    # Critic
    with st.expander("🧪 Critic Feedback"):
        st.write(st.session_state.last_response["critic"])