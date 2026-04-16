from flask import Flask, request, jsonify
import joblib
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer

app = Flask(__name__)

# Model load karo
voting_classifier = joblib.load('voting_classifier_model_Disease_pred_97_percent_acc.pkl')
tfidf_vectorizer = joblib.load('tfidf_vectorizer_disease_nlp.joblib')
label_encoder = joblib.load('label_encoder_disease_nlp.joblib')

def preprocess_text(text):
    tokens = word_tokenize(text)
    snowball_stemmer = SnowballStemmer('english')
    tokens = [snowball_stemmer.stem(token.lower()) for token in tokens if token.isalpha()]
    return ' '.join(tokens)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    symptom_text = data['symptoms']
    processed = preprocess_text(symptom_text)
    transformed = tfidf_vectorizer.transform([processed])
    predicted = voting_classifier.predict(transformed)
    disease = label_encoder.inverse_transform(predicted)[0]
    return jsonify({'disease': disease})

if __name__ == '__main__':
    app.run(debug=True)