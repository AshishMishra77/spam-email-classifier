import streamlit as st
import pickle
import time
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ==========================================
# NLTK DOWNLOADS (RUN ONCE)
# ==========================================
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except:
    nltk.download('stopwords')

ps = PorterStemmer()

# ==========================================
# TEXT PREPROCESSING FUNCTION
# SAME AS TRAINING PIPELINE
# ==========================================
def transform_text(text):
    text = text.lower()

    # Tokenization
    text = nltk.word_tokenize(text)

    # Keep only alphanumeric words
    y = []

    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    # Remove stopwords and punctuation
    for i in text:
        if (
            i not in stopwords.words('english')
            and i not in string.punctuation
        ):
            y.append(i)

    text = y[:]
    y.clear()

    # Stemming
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Spam Mail Detector",
    page_icon="📧",
    layout="centered"
)

# ==========================================
# LOAD MODEL & VECTORIZER
# ==========================================
with open("vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>

.block-container{
    padding-top:2rem;
}

.main-title{
    text-align:center;
    font-size:48px;
    font-weight:700;
    color:#1E88E5;
}

.sub-title{
    text-align:center;
    color:gray;
    font-size:18px;
    margin-bottom:25px;
}

.result-card{
    padding:20px;
    border-radius:12px;
    text-align:center;
    font-size:22px;
    font-weight:bold;
    margin-top:20px;
}

.footer{
    text-align:center;
    padding:20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================
st.markdown("""
<div class='main-title'>
📧 Spam Mail Detector
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='sub-title'>
AI Powered Spam Mail Classification using Machine Learning & NLP
</div>
""", unsafe_allow_html=True)

# ==========================================
# DESCRIPTION
# ==========================================
st.info(
    """
    Paste an email, SMS or message below.
    The system will classify it as:

    ✅ HAM (Legitimate Message)

    🚨 SPAM (Unwanted Message)
    """
)

# ==========================================
# INPUT
# ==========================================
message = st.text_area(
    "Enter Message",
    height=220,
    placeholder="Paste your email or message here..."
)

# ==========================================
# PREDICT BUTTON
# ==========================================
if st.button(
    "🔍 Analyze Message",
    use_container_width=True
):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:

        progress_text = "Analyzing Message..."

        my_bar = st.progress(
            0,
            text=progress_text
        )

        for percent in range(100):
            time.sleep(0.01)

            my_bar.progress(
                percent + 1,
                text=progress_text
            )

        my_bar.empty()

        # ==========================
        # PREPROCESS TEXT
        # ==========================
        transformed_message = transform_text(
            message
        )

        # ==========================
        # TF-IDF TRANSFORMATION
        # ==========================
        vector_input = tfidf.transform(
            [transformed_message]
        )

        # ==========================
        # PREDICTION
        # ==========================
        prediction = model.predict(
            vector_input
        )[0]

        # ==========================
        # CONFIDENCE SCORE
        # ==========================
        try:
            confidence = (
                max(
                    model.predict_proba(
                        vector_input
                    )[0]
                ) * 100
            )
        except:
            confidence = None

        st.divider()

        # ==========================
        # SPAM
        # ==========================
        if prediction == 1:

            st.error(
                "🚨 SPAM DETECTED"
            )

            st.markdown("""
            <div class='result-card'>
            🚨 This Message Appears To Be Spam
            </div>
            """, unsafe_allow_html=True)

        # ==========================
        # HAM
        # ==========================
        else:

            st.success(
                "✅ GENUINE MESSAGE"
            )

            st.markdown("""
            <div class='result-card'>
            ✅ This Message Appears Legitimate
            </div>
            """, unsafe_allow_html=True)

        # ==========================
        # CONFIDENCE
        # ==========================
        if confidence:

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("📌 About Project")

st.sidebar.write("""
### Technologies Used

- Python
- Streamlit
- NLTK
- TF-IDF Vectorizer
- Scikit-Learn
- Machine Learning
- Pickle Serialization
""")

st.sidebar.write("---")

st.sidebar.write("""
This project automatically detects
whether an email or message is
Spam or Ham using Natural Language
Processing and Machine Learning.
""")

# ==========================================
# FOOTER
# ==========================================
st.markdown("---")

st.markdown("""
<div class='footer'>

<h4>
Made with ❤️ by
<a href="https://github.com/YOUR_GITHUB_USERNAME"
target="_blank"
style="text-decoration:none;">
Ashish
</a>
</h4>

<p style="color:gray;">
AI Powered Spam Mail Classification System
using Machine Learning and NLP
</p>

</div>
""", unsafe_allow_html=True)
