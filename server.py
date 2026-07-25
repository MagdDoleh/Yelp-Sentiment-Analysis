from flask import Flask, request, jsonify
from flask_cors import CORS
from model import predict_text   # this must exist

app = Flask(__name__)
CORS(app)

@app.route("/api/sentiment", methods=["POST"])
def sentiment_api():
    data = request.json
    text = data.get("text", "")
    result = predict_text(text)
    return jsonify({"sentiment": result})

app.run(port=5000)
