from dotenv import load_dotenv
import os
import time
import json
from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
import streamlit as st

# Load API key
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Groq Q & A Conversational Chatbot", page_icon="💬")
st.title("💬 Groq Q & A Conversational Chatbot")

# Sidebar controls
with st.sidebar:
    st.subheader("Controls")
    model_name = st.selectbox(
        "Groq Model",
        ["deepseek-r1-distill-llama-70b", "gemma2-9b-it", "llama-3.1-8b-instant"],
        index=2
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7)
    max_tokens = st.slider("Max Tokens", 50, 400, 250)
    system_prompt = st.text_area(
        "System Prompt (Rules for the assistant)",
        value="You are a helpful assistant that helps people find information. Use short, clear explanations."
    )
    st.caption("Tip: lower temperature for factual tasks; raise for brainstorming")

    if st.button("🧹 Clear Conversation"):
        st.session_state.pop("conversation", None)
        st.session_state.pop("history", None)
        st.session_state.pop("memory", None)
        st.rerun()

if not GROQ_API_KEY:
    st.error("❌ Missing GROQ_API_KEY in .env file or deployment secret.")

# Memory & history init
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)
if "history" not in st.session_state:
    st.session_state.history = []

# LLM setup
llm = ChatGroq(
    model_name=model_name,
    temperature=temperature,
    max_tokens=max_tokens,
    groq_api_key=GROQ_API_KEY,
)

conversation = ConversationChain(
    llm=llm,
    memory=st.session_state.memory,
    verbose=False
)

# Chat input
user_input = st.chat_input("Type your message here")

if user_input:
    # Save user message
    st.session_state.history.append(("user", user_input))

    prompt_with_system = f"[System]\n{system_prompt}\n\n{user_input}"
    response = conversation.predict(input=prompt_with_system)

    # Save AI response
    st.session_state.history.append(("assistant", response))

# Display conversation (👈 yahan pe order fix kiya hai: pehle user phir AI)
for i in range(0, len(st.session_state.history), 2):
    if i < len(st.session_state.history):
        role, message = st.session_state.history[i]
        if role == "user":
            st.chat_message("user").write(message)

    if i + 1 < len(st.session_state.history):
        role, message = st.session_state.history[i + 1]
        if role == "assistant":
            st.chat_message("assistant").write(message)

# Download conversation
if st.session_state.history:
    save_data = [{"role": r, "text": t} for r, t in st.session_state.history]
    st.download_button(
        "⬇️ Download chat JSON",
        data=json.dumps(save_data, ensure_ascii=False, indent=2),
        file_name="chat_history.json",
        mime="application/json",
    )
