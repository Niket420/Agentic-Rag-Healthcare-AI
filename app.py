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

# -----------------------
# SIDEBAR
# -----------------------
st.sidebar.title("Chats History")

if st.sidebar.button("➕ New Chat"):
    chat_id = f"chat_{len(st.session_state.conversations) + 1}"
    st.session_state.conversations[chat_id] = []
    st.session_state.current_chat = chat_id

for chat_id in list(st.session_state.conversations.keys()):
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

st.title("🧠 Agentic RAG — Healthcare AI")

# -----------------------
# DISPLAY CHAT HISTORY (each message with its own details)
# -----------------------
for i, chat in enumerate(chat_history):
    with st.chat_message("user"):
        st.write(chat["user"])

    with st.chat_message("assistant"):
        st.write(chat["assistant"])

    # Show details for every message, not just the last
    if chat.get("details"):
        details = chat["details"]
        st.markdown("**🔍 Other Detail**")
        col1, col2, col3 = st.columns(3)

        with col1:
            with st.expander("🧠 Chain of Thought"):
                st.write(details["answer"])

        with col2:
            with st.expander("📚 Sources"):
                for c in details["context"]:
                    meta = c["metadata"]
                    st.markdown(f"**{meta['doc_id']} — {meta['title']}**")
                    st.markdown(f"[Open Source]({meta['source']})")
                    st.write("---")

        with col3:
            with st.expander("🧪 Critic Feedback"):
                st.write(details["critic"])

        st.write("")  # spacing between turns

# -----------------------
# CHAT INPUT
# -----------------------
query = st.chat_input("Ask a question...")

if query:
    answer, critic_feedback, context = run_pipeline(
        query, index, id_to_doc, history=chat_history
    )

    # Save message WITH its details
    chat_history.append({
        "user": query,
        "assistant": answer,
        "details": {
            "answer": answer,
            "critic": critic_feedback,
            "context": context
        }
    })

    st.rerun()