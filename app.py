import string
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ Support Chatbot", page_icon="💬")

FAQ_DATA = [
    {
        "question": "What are your shipping options and delivery times?",
        "answer": "We offer Standard Shipping (3-5 business days) and Express Shipping (1-2 business days). Orders over $50 qualify for free standard shipping."
    },
    {
        "question": "How can I track my order?",
        "answer": "Once your order ships, you will receive an email with a tracking link. You can also check live status in the 'My Orders' section of your account."
    },
    {
        "question": "What is your return and refund policy?",
        "answer": "You can return any unused item in its original packaging within 30 days of delivery for a full refund. Refunds are processed within 5-7 business days."
    },
    {
        "question": "Do your electronics come with a warranty?",
        "answer": "Yes, all electronic products include a 1-year manufacturer warranty covering hardware defects."
    },
    {
        "question": "What payment methods do you accept?",
        "answer": "We accept Visa, MasterCard, American Express, PayPal, UPI, and major debit cards."
    },
    {
        "question": "How do I cancel or modify my order?",
        "answer": "Orders can be canceled or modified within 2 hours of placement from your account dashboard before they enter the shipping stage."
    },
    {
        "question": "Do you offer international shipping?",
        "answer": "Yes, we ship to over 40 countries worldwide. International delivery takes 7-14 business days depending on customs clearance."
    },
    {
        "question": "How can I contact customer support?",
        "answer": "You can reach our support team 24/7 via live chat, email at support@techstore.com, or by calling 1-800-555-0199."
    },
    {
        "question": "Are there student discounts available?",
        "answer": "Yes! Students with a valid .edu or institutional email ID get 15% off on all laptops and accessories."
    },
    {
        "question": "What should I do if I receive a damaged item?",
        "answer": "Please report damaged items within 48 hours of delivery with photos of the package, and we will send a free replacement immediately."
    }
]

@st.cache_resource
def load_nlp_model():
    for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        nltk.download(resource, quiet=True)

    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))

    def preprocess(text: str) -> str:
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        tokens = word_tokenize(text)
        cleaned = [
            lemmatizer.lemmatize(word)
            for word in tokens
            if word.isalnum() and word not in stop_words
        ]
        return " ".join(cleaned)

    questions = [item["question"] for item in FAQ_DATA]
    answers = [item["answer"] for item in FAQ_DATA]
    processed_questions = [preprocess(q) for q in questions]

    vectorizer = TfidfVectorizer()
    faq_vectors = vectorizer.fit_transform(processed_questions)
    return preprocess, vectorizer, faq_vectors, questions, answers

preprocess_text, vectorizer, faq_vectors, questions, answers = load_nlp_model()

def get_chatbot_response(user_query: str, threshold: float = 0.25) -> str:
    processed_query = preprocess_text(user_query)
    if not processed_query.strip():
        return "Please enter a valid question so I can help you."

    query_vector = vectorizer.transform([processed_query])
    similarities = cosine_similarity(query_vector, faq_vectors).flatten()

    best_idx = similarities.argmax()
    best_score = similarities[best_idx]

    if best_score < threshold:
        return "I couldn't find an exact match. Try asking about shipping, returns, warranty, payments, or order tracking."

    return f"{answers[best_idx]}\n\n*Matched FAQ: \"{questions[best_idx]}\" (Similarity: {best_score:.0%})*"

st.title("💬 Customer Support FAQ Chatbot")
st.caption("AI Tech Gen Technologies Internship — Task 2 (NLTK + TF-IDF Cosine Similarity)")

with st.expander("View Sample Questions You Can Ask"):
    for q in questions:
        st.write(f"- {q}")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Ask me any question about shipping, returns, payments, warranty, or order tracking."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Type your question here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply = get_chatbot_response(prompt)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
