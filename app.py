import streamlit as st
import joblib
import time

# -----------------------------
# Load Model and Vectorizer
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("logreg_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

logreg_model, tfidf = load_model()

def predict_sentiment(text):
    text_tfidf = tfidf.transform([text])
    prediction = logreg_model.predict(text_tfidf)[0].lower()
    return prediction

# -----------------------------
# Streamlit Config
# -----------------------------
st.set_page_config(page_title="Sentiment Chatbot", page_icon="💬", layout="centered")

# -----------------------------
# Session States
# -----------------------------
if "page" not in st.session_state:
    st.session_state.page = "welcome"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "input_counter" not in st.session_state:
    st.session_state.input_counter = 0

# -----------------------------
# Global Styles
# -----------------------------
st.markdown("""
<style>
/* General App Look */
.stApp {
    background: radial-gradient(circle at top left, #f9d5d3, #f6f1e7 40%, #d7f3d0);
    font-family: 'Poppins', sans-serif;
    overflow: hidden !important;
}

/* Hide Streamlit branding */
header, footer {visibility: hidden !important;}
section[data-testid="stSidebar"] {display: none !important;}

/* Chat Layout */
.chat-wrapper {
    position: absolute;
    top: 160px;
    bottom: 110px;
    left: 50%;
    transform: translateX(-50%);
    width: 100%;
    max-width: 720px;
    overflow-y: auto;
    padding: 10px 20px 100px;
    scroll-behavior: smooth;
}

/* Input Box Container */
.chat-input-container {
    position: fixed;
    bottom: 25px;
    left: 50%;
    transform: translateX(-50%);
    width: 100%;
    max-width: 720px;
    background: rgba(255,255,255,0.7);
    border: 1.5px solid #f1c8cb;
    border-radius: 35px;
    backdrop-filter: blur(12px);
    box-shadow: 0 6px 16px rgba(241,200,203,0.4);
    padding: 10px 18px;
    display: flex;
    align-items: center;
    gap: 10px;
}

/* Input Text Field */
input[type="text"] {
    flex: 1;
    border: none !important;
    background: transparent !important;
    color: #333 !important;
    font-size: 1em !important;
    font-family: 'Poppins', sans-serif !important;
}
input[type="text"]:focus {
    outline: none !important;
}

/* Send Button */
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #f1c8cb, #f8a5b5);
    color: white;
    font-weight: 600;
    border-radius: 25px;
    border: none;
    height: 42px;
    padding: 0 20px;
    transition: 0.3s ease;
    box-shadow: 0 4px 10px rgba(248,165,181,0.4);
}
div[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 16px rgba(248,165,181,0.5);
}

/* Chat Header */
.chat-header {
    text-align: center;
    padding: 70px 35px 40px;
    margin: auto;
    border-radius: 35px;
    background: rgba(255,255,255,0.6);
    box-shadow: 0 6px 20px rgba(241, 200, 203, 0.4);
    animation: fadeSlideIn 0.8s ease;
    width: fit-content;
}
.chat-header h1 {
    font-size: 2.5em;
    font-weight: 700;
    background: linear-gradient(90deg, #f1c8cb, #9cad8c, #f1c8cb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.chat-header p { color: #444; font-size: 1.1em; }

/* Messages */
.user-msg, .bot-msg {
    opacity: 0;
    animation: fadeIn 0.4s forwards;
}
@keyframes fadeIn { to {opacity: 1;} }

.user-msg {
    background: rgba(241, 200, 203, 0.85);
    color: #333;
    padding: 12px 18px;
    border-radius: 18px 18px 4px 18px;
    margin: 10px 0 10px auto;
    width: fit-content;
    max-width: 85%;
    backdrop-filter: blur(8px);
    box-shadow: 0 3px 10px rgba(0,0,0,0.1);
}
.bot-msg {
    background: rgba(156, 173, 140, 0.85);
    color: #333;
    padding: 12px 18px;
    border-radius: 18px 18px 18px 4px;
    margin: 10px auto 10px 0;
    width: fit-content;
    max-width: 85%;
    backdrop-filter: blur(8px);
    box-shadow: 0 3px 10px rgba(0,0,0,0.1);
}

/* Welcome Animation */
@keyframes fadeSlideIn {
    from {opacity: 0; transform: translateY(30px);}
    to {opacity: 1; transform: translateY(0);}
}

/* Fade Transition when redirecting */
.fade-out {
    animation: fadeOut 0.7s forwards;
}
@keyframes fadeOut {
    from {opacity: 1;}
    to {opacity: 0;}
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Welcome Page
# -----------------------------
if st.session_state.page == "welcome":
    st.markdown("""
    <div class="chat-header" id="welcome-container">
        <h1>💬 Welcome to Sentiment ChatBot</h1>
        <p>Understand your product reviews through AI sentiment analysis.<br>
        Click below to begin!</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2,1,2])
    with col2:
        if st.button("✨ Get Started"):
            st.session_state.page = "chat"
            st.session_state.start_time = time.time()
            st.markdown("<script>document.getElementById('welcome-container').classList.add('fade-out');</script>", unsafe_allow_html=True)
            time.sleep(0.6)
            st.rerun()

# -----------------------------
# Chat Page
# -----------------------------
if st.session_state.page == "chat":
    st.markdown("""
    <div class="chat-header">
        <h1>💬 Sentiment ChatBot</h1>
        <p>Type your product review, and I’ll tell you if it’s positive, neutral, or negative.</p>
    </div>
    """, unsafe_allow_html=True)

    # Scrollable messages container
    st.markdown("<div class='chat-wrapper' id='chat-wrapper'>", unsafe_allow_html=True)
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"<div class='user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='bot-msg'>{msg['content']}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Fixed input bar
    st.markdown("<div class='chat-input-container'>", unsafe_allow_html=True)
    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Your review:",
            placeholder="Type your review here...",
            label_visibility="collapsed",
            key=f"input_{st.session_state.input_counter}"
        )
        submitted = st.form_submit_button("Send")
    st.markdown("</div>", unsafe_allow_html=True)

    if submitted and user_input.strip():
        st.session_state.messages.append({"role": "user", "content": user_input})
        prediction = predict_sentiment(user_input)
        if prediction == "positive":
            bot_msg = "That’s wonderful! Thanks for your positive feedback! 🌸"
        elif prediction == "negative":
            bot_msg = "I’m sorry it didn’t meet your expectations, but thank you for sharing. 😔"
        else:
            bot_msg = "Thanks for your review — every opinion helps! 🙂"
        bot_msg += f"<br><span style='font-size:0.85em;color:#555;'>Sentiment: {prediction.capitalize()}</span>"
        st.session_state.messages.append({"role": "bot", "content": bot_msg})
        st.session_state.input_counter += 1
        st.rerun()

    # Auto-scroll the chat area (not the page)
    st.markdown("""
    <script>
    const chatBox = window.parent.document.querySelector('.chat-wrapper');
    if (chatBox) {
        setTimeout(() => {
            chatBox.scrollTop = chatBox.scrollHeight;
        }, 200);
    }
    </script>
    """, unsafe_allow_html=True)
