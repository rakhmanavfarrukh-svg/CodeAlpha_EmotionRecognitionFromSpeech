"""Animate the CNN + BiLSTM learning: confusion matrix on two unseen speakers after every epoch.

Trains fold 1 of train.py again with the same settings. Writes results/training.gif
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

from features import LABELS, augment, dataset_files, load_audio, mfcc
from train import COPIES, EPOCHS, SEED, build_model, fit

GREEN, ORANGE, BLUE, GREY = "#15803d", "#c2410c", "#1d4ed8", "#4b5563"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def to_image(fig):
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def save_gif(frames, path, ms=450, last_ms=3500):
    # One shared palette, built from a middle and the last frame, keeps colours stable.
    w, h = frames[-1].size
    both = Image.new("RGB", (w, 2 * h))
    both.paste(frames[len(frames) // 2], (0, 0))
    both.paste(frames[-1], (0, h))
    palette = both.quantize(200)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                   duration=[ms] * (len(frames) - 1) + [last_ms])


class Recorder(tf.keras.callbacks.Callback):
    def __init__(self, X):
        super().__init__()
        self.X, self.preds, self.train_acc = X, [], []

    def on_epoch_end(self, epoch, logs=None):
        self.preds.append(self.model.predict(self.X, verbose=0).argmax(1))
        self.train_acc.append(logs["accuracy"])


def main():
    files, y, speakers = dataset_files()
    rng = np.random.default_rng(SEED)
    audio = [load_audio(f) for f in files]
    clean = np.stack([mfcc(a) for a in audio])
    extra = np.stack([[mfcc(augment(a, rng)) for a in audio] for _ in range(COPIES)])
    tr, te = next(GroupKFold(5).split(clean, y, speakers))
    rec = Recorder(clean[te])
    # Only recorded, never used to stop or tune the training.
    fit(np.concatenate([clean[tr], *(e[tr] for e in extra)]), np.tile(y[tr], COPIES + 1), [rec])
    acc = [float((p == y[te]).mean()) for p in rec.preds]

    frames = []
    for k, pred in enumerate(rec.preds):
        fig, ax = plt.subplots(1, 2, figsize=(10.4, 5.4), dpi=95, width_ratios=[1.15, 1])
        fig.suptitle(f"CNN + BiLSTM: epoch {k + 1} of {EPOCHS}", x=0.03, ha="left", fontsize=18, weight="bold")
        cm = confusion_matrix(y[te], pred, labels=range(len(LABELS)), normalize="true")
        ax[0].imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                if cm[i, j] >= 0.005:
                    ax[0].text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=9,
                               color="white" if cm[i, j] > 0.55 else "black")
        ax[0].set_xticks(range(len(LABELS)), LABELS, rotation=35, ha="right")
        ax[0].set_yticks(range(len(LABELS)), LABELS)
        ax[0].set(xlabel="Predicted", ylabel="True", title=f"{len(te)} clips from 2 unseen speakers")
        e = range(1, k + 2)
        ax[1].plot(e, np.array(rec.train_acc[:k + 1]) * 100, color=ORANGE, lw=2, label="training speakers")
        ax[1].plot(e, np.array(acc[:k + 1]) * 100, color=BLUE, lw=2, label="unseen speakers")
        ax[1].set(xlim=(0, EPOCHS + 1), ylim=(0, 100), xlabel="Epoch", ylabel="Accuracy, %",
                  title=f"Unseen speakers: {acc[k]:.0%}")
        ax[1].grid(alpha=0.25)
        ax[1].legend(frameon=False, loc="lower right")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        frames.append(to_image(fig))
    save_gif(frames, "results/training.gif")
    print("accuracy, first and last epoch:", acc[0], acc[-1], "train", rec.train_acc[-1], "speakers", sorted(set(speakers[te])))


if __name__ == "__main__":
    main()
