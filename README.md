# Emotion Recognition from Speech

CodeAlpha Machine Learning Internship, Task 2.

Recognises seven emotions (anger, boredom, disgust, fear, happiness, sadness, neutral) in speech. It uses MFCC features and a CNN + BiLSTM network, trained on EMO-DB: 535 recordings by 10 German actors.

## Results

Speaker-independent 5-fold cross-validation: every recording is scored by a model that has never heard that speaker.

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| CNN + BiLSTM | 0.613 | 0.591 | 0.596 |
| SVM on MFCC, pitch and energy statistics | **0.650** | **0.617** | **0.624** |
| Always the most frequent class | 0.237 | 0.143 | 0.055 |

**The simple SVM beats the neural network here.** With only 535 recordings, a deep model has too little data to pull ahead, even with augmentation.

Many published projects report 90% or more on this dataset. Scores like that often come from a random split, where the same actor is in both the training and test sets, and the model can partly learn voices instead of emotions. The numbers above are lower because the test is harder.

![Confusion matrices](results/confusion_matrix.png)

## Watch it learn

![CNN + BiLSTM training](results/training.gif)

Left: the confusion matrix on two speakers the network has never heard, after every epoch. Right: accuracy on training speakers keeps climbing to 93%, while unseen speakers level off below 70%. That gap is overfitting, the main difficulty with a dataset this small.

This is fold 1 of 5, which ends at 68%. The average over all five folds is the 61% in the table. [MP4 version](results/training.mp4). Made by `visualize_training.py`.

## How it works

1. **Audio**: resampled to 16 kHz, silence trimmed, peak normalised.
2. **Features**: 40 MFCCs with first and second derivatives, normalised per recording.
3. **Augmentation**: three altered copies of each training recording (pitch, speed, noise). Test recordings are never altered.
4. **Network**: two Conv1D blocks, a bidirectional LSTM, average and max pooling, softmax.
5. **Fixed epochs**: no early stopping on the test speakers.

## Run it

Needs Git, which fetches the dataset (about 50 MB).

```bash
pip install -r requirements.txt
python train.py
python predict.py recording.wav   # prints both models' answers
```

The saved models are trained on all ten speakers. Testing them on EMO-DB files will look better than the table above, because they have already heard those files.

## Limitations

The speech is acted, in German, and recorded in a studio. Expect lower accuracy on spontaneous speech, other languages or noisy recordings.

## Data

Burkhardt et al., *A Database of German Emotional Speech*, Interspeech 2005. Downloaded from a [GitHub copy](https://github.com/HaoTse/emotion-recognition).
