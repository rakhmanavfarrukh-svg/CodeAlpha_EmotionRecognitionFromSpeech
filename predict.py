"""Predict the emotion in a speech recording.

Usage: python predict.py recording.wav
"""
import json
import sys

import joblib
import tensorflow as tf

from features import load_audio, mfcc, statistics

if len(sys.argv) < 2:
    sys.exit(__doc__)
labels = json.load(open("models/labels.json"))
model = tf.keras.models.load_model("models/emotion_cnn_lstm.keras")
audio = load_audio(sys.argv[1])
proba = model.predict(mfcc(audio)[None], verbose=0)[0]
print("CNN + BiLSTM")
for i in proba.argsort()[::-1]:
    print(f"  {labels[i]:<10} {proba[i]:.1%}")
print("SVM:", labels[joblib.load("models/emotion_svm.joblib").predict([statistics(audio)])[0]])
