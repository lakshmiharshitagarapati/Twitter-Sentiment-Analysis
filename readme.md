SENTIMENT ANALYSIS ON TWEETS 


This project performs sentiment analysis on tweets  to classify them as positive or negative. It uses TF-IDF feature extraction and a Logistic Regression model trained on a labeled dataset.

🚀 Features

* Preprocessed text data (cleaning, tokenization, stopword removal).
* TF-IDF vectorization for feature extraction.
* Logistic Regression classifier.
* Achieved 77% accuracy on the test dataset.
* Can predict sentiment for new custom sentences.

Structure 

├── code.ipynb   # Jupyter Notebook with full code
├── training_data.csv           # Dataset (or add link if too large)
├── sentiment_model.pkl         # Saved trained model
├── tfidf_vectorizer.pkl        # Saved TF-IDF vectorizer
├── readme.md                   # Project documentation

Installation

Clone the repository:

git clone https://github.com/<your-username>/sentiment-analysis.git
cd sentiment-analysis
 
 Install dependencies:

pip install -r requirements.txt


RESULTS 
Accuracy: 77% on test data.
Logistic Regression showed strong baseline performance.

Future Improvements : 
Try advanced models (Naive Bayes, SVM, Neural Networks).
Use word embeddings (Word2Vec, GloVe, BERT).
Build a simple Streamlit web app for interactive demo.

For Predicting On New Sentences :
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Example prediction
sample_texts = ["I love this movie, it was amazing!", 
                "This was the worst film I have ever seen."]

sample_features = vectorizer.transform(sample_texts)
predictions = model.predict(sample_features)

for text, pred in zip(sample_texts, predictions):
    sentiment = "Positive 😀" if pred == 1 else "Negative 😡"
    print(f"Text: {text} -> Sentiment: {sentiment}")

