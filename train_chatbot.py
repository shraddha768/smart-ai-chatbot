# train_chatbot.py

import numpy as np
import random
import json
import pickle
import nltk
import matplotlib.pyplot as plt

from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import SGD

# Download nltk packages
nltk.download('punkt')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

# Load intents file
with open('intents.json') as file:
    intents = json.load(file)

words = []
classes = []
documents = []
ignore_letters = ['?', '!', '.', ',']

# Read patterns
for intent in intents['intents']:

    for pattern in intent['patterns']:

        word_list = nltk.word_tokenize(pattern)

        words.extend(word_list)

        documents.append((word_list, intent['tag']))

        if intent['tag'] not in classes:
            classes.append(intent['tag'])

# Lemmatize and sort words
words = [lemmatizer.lemmatize(word.lower()) for word in words if word not in ignore_letters]

words = sorted(set(words))

classes = sorted(set(classes))

# Save words and classes
pickle.dump(words, open('words.pkl', 'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

# Training data
training = []

output_empty = [0] * len(classes)

for document in documents:

    bag = []

    word_patterns = document[0]

    word_patterns = [lemmatizer.lemmatize(word.lower()) for word in word_patterns]

    for word in words:

        bag.append(1) if word in word_patterns else bag.append(0)

    output_row = list(output_empty)

    output_row[classes.index(document[1])] = 1

    training.append([bag, output_row])

# Shuffle training
random.shuffle(training)

training = np.array(training, dtype=object)

# Split data
train_x = list(training[:, 0])

train_y = list(training[:, 1])

# Build model
model = Sequential()

model.add(Input(shape=(len(train_x[0]),)))

model.add(Dense(128, activation='relu'))

model.add(Dropout(0.5))

model.add(Dense(64, activation='relu'))

model.add(Dropout(0.5))

model.add(Dense(len(train_y[0]), activation='softmax'))

# Compile model
sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)

model.compile(
    loss='categorical_crossentropy',
    optimizer=sgd,
    metrics=['accuracy']
)

# Train model
history = model.fit(
    np.array(train_x),
    np.array(train_y),
    epochs=200,
    batch_size=5,
    verbose=1
)

# Save model
model.save('chatbot_model.keras')

print("Model Created Successfully!")

# -----------------------------
# Accuracy Graph
# -----------------------------

plt.plot(history.history['accuracy'])

plt.title('Chatbot Model Accuracy')

plt.xlabel('Epoch')

plt.ylabel('Accuracy')

plt.grid(True)

plt.show()

# -----------------------------
# Loss Graph
# -----------------------------

plt.plot(history.history['loss'])

plt.title('Chatbot Model Loss')

plt.xlabel('Epoch')

plt.ylabel('Loss')

plt.grid(True)

plt.show()

# -----------------------------
# Final Accuracy
# -----------------------------

final_accuracy = history.history['accuracy'][-1] * 100

print(f"\nFinal Accuracy: {final_accuracy:.2f}%")