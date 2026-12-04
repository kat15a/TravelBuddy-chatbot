
import streamlit as st

from transformers.utils import logging
logging.set_verbosity_error()

from transformers import pipeline
from transformers import BlenderbotTokenizer, BlenderbotForConditionalGeneration


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="TravelBuddy | AI Travel Assistant",
    page_icon="✈️",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1220, #111c32);
    color: white;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    max-width: 1150px;
}

.hero {
    background: linear-gradient(120deg, #2563eb, #7c3aed);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
    color: white;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    font-size: 17px;
    color: #e0e7ff;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
    color: #ffffff;
}

.info-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
}

.info-card h3 {
    color: #93c5fd;
    font-size: 18px;
}

.info-card p {
    color: #cbd5e1;
    font-size: 14px;
}

[data-testid="stChatMessage"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stChatInput"] {
    border-radius: 15px;
}

[data-testid="stSidebar"] {
    background: #111827;
}

[data-testid="stSidebar"] h2 {
    color: #93c5fd;
}

.stButton > button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 15px;
    width: 100%;
}

.stButton > button:hover {
    background: #7c3aed;
    color: white;
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 13px;
    margin-top: 35px;
    padding: 20px;
    background: #1e293b;
    border-radius: 15px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## ✈️ TravelBuddy")

    st.caption("AI POWERED TRAVEL ASSISTANT")

    st.divider()

    st.markdown("### 🌍 About Project")

    st.write(
        "TravelBuddy is an AI chatbot that helps "
        "users explore travel destinations and "
        "ask travel-related questions."
    )

    st.divider()

    st.markdown("### 🤖 Technology")

    st.write("• Python")
    st.write("• Hugging Face Transformers")
    st.write("• BlenderBot 400M")
    st.write("• PyTorch")
    st.write("• Streamlit")

    st.divider()

    st.markdown("### 💬 Conversation")

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.conversation = []
        st.rerun()

    st.caption("Built with Hugging Face Transformers")


# ---------------- HEADER ----------------

st.markdown(
    """
<div class="hero">
<h1>✈️ TravelBuddy</h1>
<p>Your Personal AI Travel Assistant</p>
<p>Discover destinations, explore new places
and get travel inspiration through AI.</p>
</div>
""",
    unsafe_allow_html=True
)


# ---------------- LOAD BLENDERBOT MODEL ----------------

@st.cache_resource
def load_model():

    model_name = "facebook/blenderbot-400M-distill"

    tokenizer = BlenderbotTokenizer.from_pretrained(model_name)

    model = BlenderbotForConditionalGeneration.from_pretrained(model_name)

    return tokenizer, model


tokenizer, model = load_model()


# ---------------- CONVERSATION HISTORY ----------------

if "conversation" not in st.session_state:

    st.session_state.conversation = []


# ---------------- WELCOME SECTION ----------------

if not st.session_state.conversation:

    st.markdown(
        '<div class="section-title">👋 Welcome, Explorer!</div>',
        unsafe_allow_html=True
    )

    st.write(
        "I'm TravelBuddy. Ask me anything and let's "
        "explore the world together!"
    )

    st.markdown(
        '<div class="section-title">✨ Explore with TravelBuddy</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="info-card">
        <h3>🏖️ Beach Destinations</h3>
        <p>Discover beautiful beaches and summer destinations.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
        <h3>🏔️ Mountain Trips</h3>
        <p>Explore peaceful mountains and adventurous places.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="info-card">
        <h3>🌆 City Exploration</h3>
        <p>Find interesting cities and cultural destinations.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">💡 Try asking</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("- Best places to visit during summer")
        st.markdown("- Which are the best beach destinations?")

    with col2:

        st.markdown("- Suggest some mountain destinations")
        st.markdown("- What are some beautiful places to visit?")


# ---------------- DISPLAY CHAT HISTORY ----------------

else:

    st.markdown("### 💬 Your Conversation")

    for turn in st.session_state.conversation:

        with st.chat_message(turn["role"]):

            st.write(turn["content"])


# ---------------- USER INPUT ----------------

user_message = st.chat_input(
    "Ask TravelBuddy about your next destination..."
)


if user_message:

    # Add user message to conversation

    st.session_state.conversation.append(
        {
            "role": "user",
            "content": user_message
        }
    )

    with st.chat_message("user"):

        st.write(user_message)


    # Join conversation history

    chat_history_string = "  ".join(
        [turn["content"] for turn in st.session_state.conversation]
    )


    # Tokenize input

    inputs = tokenizer(
        chat_history_string,
        return_tensors="pt"
    )


    # Generate response

    with st.chat_message("assistant"):

        with st.spinner("TravelBuddy is thinking..."):

            res_ids = model.generate(
                **inputs,
                max_new_tokens=100
            )

            new_response = tokenizer.decode(
                res_ids[0],
                skip_special_tokens=True
            ).strip()

            st.write(new_response)


    # Save assistant response

    st.session_state.conversation.append(
        {
            "role": "assistant",
            "content": new_response
        }
    )


# ---------------- FOOTER ----------------

st.markdown(
    """
<div class="footer">
✈️ TravelBuddy | AI Travel Assistant
<br><br>
Powered by Hugging Face Transformers and BlenderBot
</div>
""",
    unsafe_allow_html=True
)
