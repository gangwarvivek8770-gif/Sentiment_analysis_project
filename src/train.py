import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# Load train data
df = pd.read_csv('../data/train_data.csv')
X_train = df['text']
y_train_strings = df['label']

# Encode to numbers for training
label_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
y_train = y_train_strings.map(label_mapping)

# Create pipeline: TF-IDF + Logistic Regression (multi-class)
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
    ('clf', LogisticRegression(multi_class='ovr', random_state=42))
])

# Train
pipeline.fit(X_train, y_train)

# Save model and vectorizer separately for testing
joblib.dump(pipeline.named_steps['tfidf'], '../models/tfidf_vectorizer.pkl')
joblib.dump(pipeline.named_steps['clf'], '../models/logistic_regression_model.pkl')

print("Training complete. Model and vectorizer saved.")