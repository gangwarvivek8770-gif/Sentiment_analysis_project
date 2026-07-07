from flask import Flask, request, render_template, jsonify
import joblib

# Load trained model and vectorizer
tfidf = joblib.load('models/tfidf_vectorizer.pkl')
model = joblib.load('models/logistic_regression_model.pkl')

# Mapping for predictions
level_mapping_reverse = {0: 'negative', 1: 'neutral', 2: 'positive'}

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'Please enter some text.'})
    
    # Preprocess and predict
    text_tfidf = tfidf.transform([text.lower()])
    pred_numeric = model.predict(text_tfidf)[0]
    prediction = level_mapping_reverse.get(pred_numeric, 'unknown')
    
    return jsonify({'prediction': prediction, 'text': text})

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    data = request.get_json()
    texts = data.get('texts', [])
    if not texts:
        return jsonify({'error': 'No texts provided.'})
    
    results = []
    for text in texts:
        text = text.strip()
        if text:
            text_tfidf = tfidf.transform([text.lower()])
            pred_numeric = model.predict(text_tfidf)[0]
            prediction = level_mapping_reverse.get(pred_numeric, 'unknown')
            results.append({'text': text, 'prediction': prediction})
    
    return jsonify({'results': results})

if __name__ == '__main__':
    app.run(debug=True)
