import joblib

# Load saved vectorizer and model
tfidf = joblib.load('../models/tfidf_vectorizer.pkl')
model = joblib.load('../models/logistic_regression_model.pkl')

# Mapping for multi-class
label_mapping_reverse = {0: 'negative', 1: 'neutral', 2: 'positive'}

def predict_sentiment(text):
    """
    Predict sentiment for a single review or list of reviews.
    Input: string or list of strings.
    Output: list of predicted sentiment labels (e.g., 'positive').
    """
    if isinstance(text, str):
        text = [text]
    
    # Transform using TF-IDF
    text_tfidf = tfidf.transform(text)
    
    # Predict
    predictions_numeric = model.predict(text_tfidf)
    predictions = [label_mapping_reverse.get(pred, 'unknown') for pred in predictions_numeric]
    return predictions

if __name__ == "__main__":
    # Test with sample inputs
    sample_reviews = [
        "I love this product, it's amazing!",
        "This is terrible, I hate it.",
        "It's okay, nothing special."
    ]
    
    results = predict_sentiment(sample_reviews)
    for review, sentiment in zip(sample_reviews, results):
        print(f"Review: {review}\nPredicted Sentiment: {sentiment}\n")
    
    print("Testing complete.")