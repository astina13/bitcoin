from flask import jsonify
from app import app
from app.model import predict_next

@app.route("/")
def index():
    return jsonify(predict_next())
