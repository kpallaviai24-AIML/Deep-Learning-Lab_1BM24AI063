# ============================================================
# PROGRAM 5: RNN AND BPTT USING NUMPY
# STEP 4: MFCC FEATURE EXTRACTION AND DATA PREPARATION
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
from tqdm import tqdm

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
RECORDINGS_DIR = os.path.join(DATA_DIR, "recordings")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

SAMPLE_RATE = 8000
N_MFCC = 13
N_FFT = 256
HOP_LENGTH = 128
MAX_FRAMES = 50

# ------------------------------------------------------------
# 2. FIND AUDIO FILES
# ------------------------------------------------------------

print("\nLoading spoken digit recordings...")

audio_files = sorted([
    f for f in os.listdir(RECORDINGS_DIR)
    if f.endswith(".wav")
])

print("Total audio recordings:", len(audio_files))

# ------------------------------------------------------------
# 3. EXTRACT MFCC FEATURES
# ------------------------------------------------------------

features = []
labels = []
recording_indices = []
speakers = []
truncated_count = 0

print("\nExtracting MFCC features...")

for filename in tqdm(audio_files):

    # Filename format: digit_speaker_index.wav
    match = re.match(
        r"([0-9])_([a-zA-Z]+)_([0-9]+)\.wav",
        filename
    )

    if match is None:
        print("Skipping invalid filename:", filename)
        continue

    digit = int(match.group(1))
    speaker = match.group(2)
    recording_index = int(match.group(3))

    file_path = os.path.join(RECORDINGS_DIR, filename)

    # Load audio in mono at 8000 Hz
    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Extract 13 MFCC coefficients
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # Convert shape from (13, time) to (time, 13)
    mfcc = mfcc.T

    # Pad or truncate to fixed sequence length
    if mfcc.shape[0] > MAX_FRAMES:
        truncated_count += 1
        mfcc = mfcc[:MAX_FRAMES]

    sequence_length = mfcc.shape[0]

    padded_mfcc = np.zeros(
        (MAX_FRAMES, N_MFCC),
        dtype=np.float32
    )

    padded_mfcc[:sequence_length] = mfcc

    features.append(padded_mfcc)
    labels.append(digit)
    recording_indices.append(recording_index)
    speakers.append(speaker)

# Convert lists to NumPy arrays
X = np.array(features, dtype=np.float32)
y = np.array(labels, dtype=np.int64)

recording_indices = np.array(recording_indices)
speakers = np.array(speakers)

# ------------------------------------------------------------
# 4. CREATE TRAINING AND TESTING SPLIT
# ------------------------------------------------------------

# Official FSDD split convention:
# Recording indices 0-4: Testing
# Recording indices 5-49: Training

train_mask = recording_indices >= 5
test_mask = recording_indices < 5

X_train = X[train_mask].copy()
y_train = y[train_mask]

X_test = X[test_mask].copy()
y_test = y[test_mask]

train_speakers = speakers[train_mask]
test_speakers = speakers[test_mask]

# ------------------------------------------------------------
# 5. NORMALIZE USING TRAINING DATA ONLY
# ------------------------------------------------------------

# Calculate valid sequence lengths
train_lengths = np.minimum(
    np.array([
        np.count_nonzero(np.any(seq != 0, axis=1))
        for seq in X_train
    ]),
    MAX_FRAMES
)

test_lengths = np.minimum(
    np.array([
        np.count_nonzero(np.any(seq != 0, axis=1))
        for seq in X_test
    ]),
    MAX_FRAMES
)

# Collect only valid training frames
valid_train_frames = np.concatenate([
    X_train[i, :train_lengths[i]]
    for i in range(len(X_train))
], axis=0)

feature_mean = valid_train_frames.mean(axis=0)
feature_std = valid_train_frames.std(axis=0) + 1e-8

# Normalize valid frames; padded frames remain zero
for i in range(len(X_train)):
    length = train_lengths[i]
    X_train[i, :length] = (
        X_train[i, :length] - feature_mean
    ) / feature_std

for i in range(len(X_test)):
    length = test_lengths[i]
    X_test[i, :length] = (
        X_test[i, :length] - feature_mean
    ) / feature_std

# ------------------------------------------------------------
# 6. SAVE PREPARED MFCC DATASET
# ------------------------------------------------------------

np.savez_compressed(
    os.path.join(DATA_DIR, "prepared_mfcc.npz"),
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    train_lengths=train_lengths,
    test_lengths=test_lengths,
    feature_mean=feature_mean,
    feature_std=feature_std,
    train_speakers=train_speakers,
    test_speakers=test_speakers
)

# ------------------------------------------------------------
# 7. VISUALIZE MFCC FEATURES
# ------------------------------------------------------------

sample_index = 0

plt.figure(figsize=(12, 5))

plt.imshow(
    X_train[sample_index].T,
    aspect="auto",
    origin="lower",
    cmap="viridis"
)

plt.colorbar(label="Normalized MFCC value")

plt.xlabel("Time frames")
plt.ylabel("MFCC coefficients")

plt.title(
    f"MFCC Visualization - Spoken Digit {y_train[sample_index]}"
)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mfcc_visualization.png"),
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

# ------------------------------------------------------------
# 8. DISPLAY DATASET SUMMARY
# ------------------------------------------------------------

print("\n========== MFCC DATASET SUMMARY ==========")

print("Total recordings:", len(X))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)

print("MFCC coefficients:", N_MFCC)
print("Maximum time frames:", MAX_FRAMES)
print("Truncated recordings:", truncated_count)

print("\nTraining digit distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTesting digit distribution:")
print(pd.Series(y_test).value_counts().sort_index())

print("\nPrepared MFCC dataset saved successfully!")
print("MFCC visualization saved successfully!")

# ============================================================
# STEP 5: BASIC RNN IMPLEMENTATION USING NUMPY
# ============================================================


class BasicRNN:
    def __init__(self, input_size=13, hidden_size=64,
                 output_size=10, learning_rate=0.01):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        rng = np.random.default_rng(42)

        self.Wxh = rng.normal(
            0, np.sqrt(1 / input_size),
            (hidden_size, input_size)
        )

        self.Whh = rng.normal(
            0, np.sqrt(1 / hidden_size),
            (hidden_size, hidden_size)
        )

        self.Why = rng.normal(
            0, np.sqrt(1 / hidden_size),
            (output_size, hidden_size)
        )

        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((output_size, 1))

    def softmax(self, z):
        z = z - np.max(z)
        exp_values = np.exp(z)
        return exp_values / np.sum(exp_values)

    def forward(self, sequence):

        hidden_states = {}
        inputs = []

        h_previous = np.zeros((self.hidden_size, 1))
        hidden_states[-1] = h_previous

        for t in range(sequence.shape[0]):

            x_t = sequence[t].reshape(-1, 1)
            inputs.append(x_t)

            h_t = np.tanh(
                self.Wxh @ x_t +
                self.Whh @ h_previous +
                self.bh
            )

            hidden_states[t] = h_t
            h_previous = h_t

        final_hidden = h_previous

        output_logits = self.Why @ final_hidden + self.by
        probabilities = self.softmax(output_logits)

        return probabilities, hidden_states

    def calculate_loss(self, probabilities, label):

        epsilon = 1e-12

        return -np.log(probabilities[label, 0] + epsilon)

    def loss_and_gradients(self, sequence, label):

        probabilities, hidden_states = self.forward(sequence)

        loss = self.calculate_loss(probabilities, label)

        # Initialize gradients
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)

        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)

        # Output layer gradient
        dy = probabilities.copy()
        dy[label, 0] -= 1

        final_hidden = hidden_states[sequence.shape[0] - 1]

        dWhy += dy @ final_hidden.T
        dby += dy

        # Gradient flowing into the final hidden state
        dh = self.Why.T @ dy

        # Backpropagation Through Time
        for t in reversed(range(sequence.shape[0])):

            h_t = hidden_states[t]
            h_previous = hidden_states[t - 1]

            x_t = sequence[t].reshape(-1, 1)

            # Derivative of tanh
            dh_raw = (1 - h_t ** 2) * dh

            dWxh += dh_raw @ x_t.T
            dWhh += dh_raw @ h_previous.T

            dbh += dh_raw

            dh = self.Whh.T @ dh_raw

        gradients = {
            "Wxh": dWxh,
            "Whh": dWhh,
            "Why": dWhy,
            "bh": dbh,
            "by": dby
        }

        return loss, gradients, probabilities, hidden_states

    def update_weights(self, gradients):

        # Gradient clipping helps prevent exploding gradients
        for name in gradients:
            np.clip(
                gradients[name], -5, 5,
                out=gradients[name]
            )

        self.Wxh -= self.learning_rate * gradients["Wxh"]
        self.Whh -= self.learning_rate * gradients["Whh"]
        self.Why -= self.learning_rate * gradients["Why"]

        self.bh -= self.learning_rate * gradients["bh"]
        self.by -= self.learning_rate * gradients["by"]



# ------------------------------------------------------------
# TEST BASIC RNN FORWARD PROPAGATION
# ------------------------------------------------------------

print("\n========== BASIC NUMPY RNN TEST ==========")

rnn = BasicRNN(
    input_size=13,
    hidden_size=64,
    output_size=10,
    learning_rate=0.01
)

# Test with one actual MFCC sequence
sample_sequence = X_train[0]

probabilities, hidden_states = rnn.forward(
    sample_sequence
)

predicted_digit = int(
    np.argmax(probabilities)
)

sample_label = int(y_train[0])

sample_loss = rnn.calculate_loss(
    probabilities,
    sample_label
)

print("Input sequence shape:", sample_sequence.shape)
print("Input size:", rnn.input_size)
print("Hidden size:", rnn.hidden_size)
print("Output classes:", rnn.output_size)

print("Hidden state shape:",
      hidden_states[0].shape)

print("Output probabilities:", probabilities.flatten())

print("Actual digit:", sample_label)
print("Initial predicted digit:", predicted_digit)
print("Initial loss:", sample_loss)

print("\nBasic RNN forward propagation completed!")

print("\n========== BPTT TEST ==========")

rnn = BasicRNN(
    input_size=13,
    hidden_size=64,
    output_size=10,
    learning_rate=0.01
)

sample_sequence = X_train[0]
sample_label = int(y_train[0])

loss, gradients, probabilities, hidden_states = (
    rnn.loss_and_gradients(sample_sequence, sample_label)
)

print("Actual digit:", sample_label)
print("Loss before update:", loss)

print("\nGradient shapes:")

for name, gradient in gradients.items():
    print(name, ":", gradient.shape)

rnn.update_weights(gradients)

new_probabilities, _ = rnn.forward(sample_sequence)

new_loss = rnn.calculate_loss(
    new_probabilities, sample_label
)

print("\nLoss after one update:", new_loss)
print("BPTT test completed successfully!")
