from flask import Flask, request, jsonify, render_template
import joblib
import os

app = Flask(__name__)

if not os.path.exists('model.pkl') or not os.path.exists('vectorizer.pkl'):
    raise RuntimeError("Model files not found. Run train.py first.")

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('message', '')
    
    if not text.strip():
        return jsonify({"error": "Empty message."}), 400
        
    try:
        # Vectorize text
        vec = vectorizer.transform([text])
        prediction = model.predict(vec)[0]
        
        # 'ham' or 'spam'
        is_spam = (prediction == 'spam')
        
        proba = model.predict_proba(vec)[0]
        classes = model.classes_
        confidences = {cls: float(prob) for cls, prob in zip(classes, proba)}
        
        return jsonify({
            "is_spam": is_spam,
            "prediction": prediction.upper(),
            "confidences": confidences
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=5000)
