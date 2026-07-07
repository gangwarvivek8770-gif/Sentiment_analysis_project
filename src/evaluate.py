import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load test data
df = pd.read_csv('../data/test_data.csv')
X_test = df['text']
y_test_strings = df['label']

# Encode to numbers for evaluation
label_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
y_test = y_test_strings.map(label_mapping)

# Load model and vectorizer
tfidf = joblib.load('../models/tfidf_vectorizer.pkl')
model = joblib.load('../models/logistic_regression_model.pkl')

# Transform and predict
X_test_tfidf = tfidf.transform(X_test)
y_pred = model.predict(X_test_tfidf)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['negative', 'neutral', 'positive']))  # Add labels for readability

print("Evaluation complete.")
