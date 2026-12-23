# ATG_FAQChatbot — Chatbot for FAQs (Task 2)

An NLP-powered FAQ Support Chatbot built for the **AI Tech Gen Technologies** Artificial Intelligence Internship.

## Features
- **Text Preprocessing:** Uses NLTK for tokenization, punctuation removal, stopword filtering, and WordNet lemmatization.
- **Similarity Matching:** Vectorizes FAQ questions using TF-IDF and matches user queries via Cosine Similarity.
- **Interactive Chat UI:** Built with Streamlit for real-time question answering.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
