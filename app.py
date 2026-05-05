from flask import Flask, render_template, request, jsonify
import random
import json

app = Flask(__name__)

# Load intents
with open('intents.json') as file:
    intents = json.load(file)

# Home Page
@app.route("/")
def home():
    return render_template("index.html")

# Login Page
@app.route("/login")
def login():
    return render_template("login.html")

# Chatbot Response
@app.route("/get")
def chatbot_response():
    user_message = request.args.get('msg').lower()

    for intent in intents['intents']:
        for pattern in intent['patterns']:
            if pattern.lower() in user_message:
                return random.choice(intent['responses'])

    return "Sorry, I didn't understand that."

if __name__ == "__main__":
    app.run(debug=True)