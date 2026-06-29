from flask import Flask, request, jsonify, render_template
import joblib

# Initialize the Flask application
app = Flask(__name__)

# Load the pre-trained classification model and the fitted TF-IDF vectorizer
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/')
def index():
    """Renders the main user interface page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts a JSON payload containing a text message, vectorizes it, 
    makes a spam classification prediction, and returns the classification confidence.
    """
    # Extract message from the request body
    text = request.json.get('message', '').strip()
    if not text:
        return jsonify({"error": "Empty message."}), 400
        
    # Transform raw text into TF-IDF features using the loaded vectorizer
    vec = vectorizer.transform([text])
    
    # Predict spam or ham (returns the label string e.g., 'spam' or 'ham')
    prediction = model.predict(vec)[0]
    
    # Calculate probabilities for each class
    proba = model.predict_proba(vec)[0]
    
    # Map classes to their corresponding probabilities
    confidences = dict(zip(model.classes_, proba))
    
    return jsonify({
        "is_spam": prediction == 'spam',
        "prediction": prediction.upper(),
        "confidences": confidences
    })

if __name__ == '__main__':
    # Start the local development server on port 5000
    app.run(debug=True, use_reloader=False, port=5000)
