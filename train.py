"""Speaker-independent emotion recognition on EMO-DB: CNN + BiLSTM against an SVM baseline.

Each of the 5 folds tests on 2 speakers the model has never heard.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers

from features import FRAMES, LABELS, N_MFCC, augment, dataset_files, load_audio, mfcc, statistics

# Fixed in advance; the test speakers are never used for early stopping or tuning.
EPOCHS, BATCH, COPIES, SEED = 35, 32, 3, 42


def build_model():
    inputs = layers.Input((FRAMES, 3 * N_MFCC))
    x = layers.GaussianNoise(0.1)(inputs)
    for filters in (64, 96):
        x = layers.Conv1D(filters, 5, padding="same", use_bias=False,
                          kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(3)(x)
        x = layers.Dropout(0.35)(x)
    x = layers.Bidirectional(layers.LSTM(48, return_sequences=True))(x)
    x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    x = layers.Dropout(0.5)(x)
    return tf.keras.Model(inputs, layers.Dense(len(LABELS), activation="softmax")(x))


def fit(X, y, callbacks=None):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = build_model()
    steps = EPOCHS * int(np.ceil(len(X) / BATCH))
    model.compile(tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(1.5e-3, steps)),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    w = compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=y)
    model.fit(X, y, epochs=EPOCHS, batch_size=BATCH, sample_weight=w[y].astype("float32"), verbose=0,
              callbacks=callbacks)
    return model


def build_svm():
    return make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced"))


def main():
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    files, y, speakers = dataset_files()
    print(len(files), "clips", dict(zip(LABELS, np.bincount(y).tolist())))
    rng = np.random.default_rng(SEED)
    audio = [load_audio(f) for f in files]
    clean = np.stack([mfcc(a) for a in audio])
    extra = np.stack([[mfcc(augment(a, rng)) for a in audio] for _ in range(COPIES)])
    stats = np.stack([statistics(a) for a in audio])

    proba, svm_pred = np.zeros((len(y), len(LABELS))), np.zeros(len(y), int)
    for fold, (tr, te) in enumerate(GroupKFold(5).split(clean, y, speakers), 1):
        X_tr = np.concatenate([clean[tr], *(e[tr] for e in extra)])
        proba[te] = fit(X_tr, np.tile(y[tr], COPIES + 1)).predict(clean[te], verbose=0)
        svm_pred[te] = build_svm().fit(stats[tr], y[tr]).predict(stats[te])
        print(f"fold {fold} speakers {", ".join(sorted(set(speakers[te])))} CNN-LSTM "
              f"{accuracy_score(y[te], proba[te].argmax(1)):.3f} SVM {accuracy_score(y[te], svm_pred[te]):.3f}", flush=True)
    pred = proba.argmax(1)

    rows = [{"model": n, "accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
             "macro_f1": f1_score(y, p, average="macro")}
            for n, p in [("CNN + BiLSTM", pred), ("SVM baseline", svm_pred),
                         ("Always most frequent class", np.full(len(y), np.bincount(y).argmax()))]]
    table = pd.DataFrame(rows).round(3)
    table.to_csv("results/metrics.csv", index=False)
    print(table)
    rep = classification_report(y, pred, target_names=LABELS, output_dict=True)
    pd.DataFrame(rep).T.round(3).to_csv("results/classification_report.csv")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    for a, p, t in [(ax[0], pred, "CNN + BiLSTM"), (ax[1], svm_pred, "SVM baseline")]:
        ConfusionMatrixDisplay.from_predictions(y, p, display_labels=LABELS, normalize="true", cmap="Blues",
                                                values_format=".2f", xticks_rotation=45, colorbar=False, ax=a)
        a.set_title(f"{t} (unseen speakers)")
    fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=130)

    # Final models for predict.py: same settings, trained on every speaker.
    joblib.dump(build_svm().fit(stats, y), "models/emotion_svm.joblib")
    fit(np.concatenate([clean, *extra]), np.tile(y, COPIES + 1)).save("models/emotion_cnn_lstm.keras")
    Path("models/labels.json").write_text(json.dumps(LABELS))


if __name__ == "__main__":
    main()
