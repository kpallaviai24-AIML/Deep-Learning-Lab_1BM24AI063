
"""
SELF-LEARNING PROGRAM 4
AG News Text Classification using:
1. Mean-pooled Embedding Baseline
2. Multi-Kernel 1D CNN
3. Multi-Kernel 1D CNN with Gated Convolution

The gated convolution is the student-designed extension.
An ablation compares the standard CNN and gated CNN.

Outputs are saved in the outputs/ directory at high resolution.
"""

import os
import re
import random
import time
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
TRAIN_LIMIT = 12000
TEST_LIMIT = 3000
MAX_VOCAB_SIZE = 20000
MAX_LENGTH = 80
EMBEDDING_DIM = 100
BATCH_SIZE = 128
EPOCHS = 3
LEARNING_RATE = 0.001

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# High-resolution plotting settings
plt.rcParams.update({
    "figure.figsize": (12, 7),
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def save_figure(filename):
    """Save a sharp, high-resolution figure."""
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(
        path,
        dpi=400,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close()
    print(f"Saved: {path}")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("PROGRAM 4: AG NEWS TEXT CLASSIFICATION")
print("=" * 65)
print("Device:", DEVICE)


# ============================================================
# 2. LOAD AG NEWS DATASET FROM CSV
# ============================================================

print("\nLoading AG News dataset from CSV...")

DATA_DIR = os.path.join(BASE_DIR, "data")

train_df = pd.read_csv(
    os.path.join(DATA_DIR, "train.csv"),
    header=None,
    names=["label", "title", "description"]
)

test_df = pd.read_csv(
    os.path.join(DATA_DIR, "test.csv"),
    header=None,
    names=["label", "title", "description"]
)

# Combine title and description
train_df["text"] = (
    train_df["title"].fillna("") + " " +
    train_df["description"].fillna("")
)

test_df["text"] = (
    test_df["title"].fillna("") + " " +
    test_df["description"].fillna("")
)

# Convert labels from 1-4 to 0-3
train_df["label"] = train_df["label"] - 1
test_df["label"] = test_df["label"] - 1

# Fixed subset
train_df = train_df.head(TRAIN_LIMIT)
test_df = test_df.head(TEST_LIMIT)

train_data = train_df.to_dict("records")
test_data = test_df.to_dict("records")

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))

# ============================================================
# 3. DATASET DISTRIBUTION VISUALIZATION
# ============================================================

train_labels = [int(item["label"]) for item in train_data]
class_counts = [
    train_labels.count(i) for i in range(len(CLASS_NAMES))
]

plt.figure(figsize=(10, 6))
bars = plt.bar(CLASS_NAMES, class_counts)

plt.title("AG News Training Dataset Distribution")
plt.xlabel("News Category")
plt.ylabel("Number of Articles")
plt.grid(axis="y", alpha=0.25)

for bar, count in zip(bars, class_counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(count),
        ha="center",
        va="bottom"
    )

save_figure("dataset_distribution.png")


# ============================================================
# 4. TEXT PREPROCESSING AND VOCABULARY
# ============================================================

def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


print("\nBuilding vocabulary...")

word_counter = Counter()

for item in train_data:
    word_counter.update(tokenize(item["text"]))

most_common_words = word_counter.most_common(
    MAX_VOCAB_SIZE - 2
)

vocab = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1
}

for word, _ in most_common_words:
    if word not in vocab:
        vocab[word] = len(vocab)

print("Vocabulary size:", len(vocab))


def encode_text(text):
    """Convert a news article into padded token IDs."""
    tokens = tokenize(text)

    token_ids = [
        vocab.get(token, vocab[UNK_TOKEN])
        for token in tokens[:MAX_LENGTH]
    ]

    if len(token_ids) < MAX_LENGTH:
        token_ids += [vocab[PAD_TOKEN]] * (
            MAX_LENGTH - len(token_ids)
        )

    return token_ids


# ============================================================
# 5. PYTORCH DATASET AND DATALOADER
# ============================================================

class AGNewsDataset(Dataset):

    def __init__(self, source_data):
        self.texts = [
            encode_text(item["text"])
            for item in source_data
        ]

        self.labels = [
            int(item["label"])
            for item in source_data
        ]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            torch.tensor(self.texts[index], dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long)
        )


train_dataset = AGNewsDataset(train_data)
test_dataset = AGNewsDataset(test_data)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 6. MODEL 1: MEAN-POOLED EMBEDDING BASELINE
# ============================================================

class MeanPooledClassifier(nn.Module):
    """
    Baseline:
    Word embeddings -> Mean pooling -> Fully connected classifier
    """

    def __init__(self, vocab_size, embedding_dim, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            embedding_dim,
            num_classes
        )

    def forward(self, input_ids):

        embeddings = self.embedding(input_ids)

        mask = (input_ids != 0).unsqueeze(-1).float()

        summed_embeddings = (embeddings * mask).sum(dim=1)

        token_counts = mask.sum(dim=1).clamp(min=1.0)

        mean_embeddings = summed_embeddings / token_counts

        output = self.dropout(mean_embeddings)

        return self.classifier(output)


# ============================================================
# 7. MODEL 2: MULTI-KERNEL 1D CNN
# ============================================================

class MultiKernelCNN(nn.Module):
    """
    Multiple convolution kernels learn different-sized
    text patterns, such as short and longer word combinations.
    """

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_classes,
        gated=False
    ):
        super().__init__()

        self.gated = gated

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.kernel_sizes = [3, 4, 5]
        self.num_filters = 64

        self.convolutions = nn.ModuleList()
        self.gates = nn.ModuleList()

        for kernel_size in self.kernel_sizes:

            self.convolutions.append(
                nn.Conv1d(
                    embedding_dim,
                    self.num_filters,
                    kernel_size=kernel_size,
                    padding=0
                )
            )

            if gated:
                self.gates.append(
                    nn.Conv1d(
                        embedding_dim,
                        self.num_filters,
                        kernel_size=kernel_size,
                        padding=0
                    )
                )

        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(self.num_filters)
            for _ in self.kernel_sizes
        ])

        combined_features = self.num_filters * len(
            self.kernel_sizes
        )

        self.dropout = nn.Dropout(0.4)

        self.classifier = nn.Linear(
            combined_features,
            num_classes
        )

    def forward(self, input_ids):

        embedded = self.embedding(input_ids)

        # Conv1D expects [batch, channels, sequence length].
        embedded = embedded.transpose(1, 2)

        pooled_features = []

        for index, kernel_size in enumerate(self.kernel_sizes):

            total_padding = kernel_size - 1
            left_padding = total_padding // 2
            right_padding = total_padding - left_padding

            padded_input = nn.functional.pad(
                embedded,
                (left_padding, right_padding)
            )

            features = self.convolutions[index](padded_input)

            features = self.batch_norms[index](features)

            if self.gated:
                gate_values = torch.sigmoid(
                    self.gates[index](padded_input)
                )

                # Gated convolution extension:
                # The gate controls how much of each feature is used.
                features = features * gate_values

            features = torch.relu(features)

            # Global max pooling over the sequence dimension.
            pooled = torch.max(features, dim=2).values

            pooled_features.append(pooled)

        combined = torch.cat(pooled_features, dim=1)

        combined = self.dropout(combined)

        return self.classifier(combined)


# ============================================================
# 8. TRAINING FUNCTION
# ============================================================

def train_model(model, model_name):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    print("\n" + "=" * 55)
    print("Training:", model_name)
    print("=" * 55)

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_loss = total_loss / total
        epoch_accuracy = 100.0 * correct / total

        history.append({
            "epoch": epoch + 1,
            "loss": epoch_loss,
            "accuracy": epoch_accuracy
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Accuracy: {epoch_accuracy:.2f}%"
        )

    elapsed = time.time() - start_time

    print(f"Training time: {elapsed:.2f} seconds")

    return model, history


# ============================================================
# 9. EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, model_name):

    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    average_loss = total_loss / len(all_labels)

    metrics = {
        "Model": model_name,
        "Test Loss": average_loss,
        "Accuracy (%)": accuracy * 100,
        "Precision (%)": precision * 100,
        "Recall (%)": recall * 100,
        "F1-Score (%)": f1 * 100
    }

    print("\nEvaluation:", model_name)
    for key, value in metrics.items():
        if key != "Model":
            print(f"{key}: {value:.4f}")

    return metrics, all_labels, all_predictions


# ============================================================
# 10. RUN THREE EXPERIMENTS
# ============================================================

results = []
training_histories = {}
evaluation_predictions = {}

# Experiment 1: Mean-pooled baseline
baseline = MeanPooledClassifier(
    len(vocab),
    EMBEDDING_DIM,
    len(CLASS_NAMES)
)

baseline, baseline_history = train_model(
    baseline,
    "Mean-Pooled Embedding Baseline"
)

baseline_metrics, baseline_y, baseline_pred = evaluate_model(
    baseline,
    "Mean-Pooled Embedding Baseline"
)

results.append(baseline_metrics)
training_histories["Mean-Pooled Baseline"] = baseline_history


# Experiment 2: Standard multi-kernel CNN
cnn_model = MultiKernelCNN(
    len(vocab),
    EMBEDDING_DIM,
    len(CLASS_NAMES),
    gated=False
)

cnn_model, cnn_history = train_model(
    cnn_model,
    "Multi-Kernel 1D CNN"
)

cnn_metrics, cnn_y, cnn_pred = evaluate_model(
    cnn_model,
    "Multi-Kernel 1D CNN"
)

results.append(cnn_metrics)
training_histories["Multi-Kernel CNN"] = cnn_history


# Experiment 3: Gated multi-kernel CNN
gated_model = MultiKernelCNN(
    len(vocab),
    EMBEDDING_DIM,
    len(CLASS_NAMES),
    gated=True
)

gated_model, gated_history = train_model(
    gated_model,
    "Multi-Kernel CNN with Gated Convolution"
)

gated_metrics, gated_y, gated_pred = evaluate_model(
    gated_model,
    "Multi-Kernel CNN with Gated Convolution"
)

results.append(gated_metrics)
training_histories["Gated Multi-Kernel CNN"] = gated_history

evaluation_predictions["Gated Multi-Kernel CNN"] = (
    gated_y,
    gated_pred
)


# ============================================================
# 11. SAVE RESULTS TO CSV
# ============================================================

results_df = pd.DataFrame(results)

csv_path = os.path.join(OUTPUT_DIR, "results.csv")

results_df.to_csv(csv_path, index=False)

print("\nResults saved to:", csv_path)
print("\nFinal model comparison:")
print(results_df.to_string(index=False))


# ============================================================
# 12. TRAINING LOSS VISUALIZATION
# ============================================================

plt.figure(figsize=(12, 7))

for model_name, history in training_histories.items():

    epochs = [item["epoch"] for item in history]
    losses = [item["loss"] for item in history]

    plt.plot(
        epochs,
        losses,
        marker="o",
        linewidth=2.5,
        label=model_name
    )

plt.title("Training Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.xticks(range(1, EPOCHS + 1))
plt.legend()
plt.grid(alpha=0.3)

save_figure("training_loss.png")


# ============================================================
# 13. MODEL ACCURACY COMPARISON
# ============================================================

plt.figure(figsize=(11, 7))

model_names = results_df["Model"].tolist()
accuracies = results_df["Accuracy (%)"].tolist()

bars = plt.bar(
    model_names,
    accuracies
)

plt.title("AG News Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.xticks(rotation=12, ha="right")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

for bar, accuracy in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy:.2f}%",
        ha="center"
    )

save_figure("model_accuracy_comparison.png")


# ============================================================
# 14. ABLATION STUDY
# ============================================================

ablation_names = [
    "Standard Multi-Kernel CNN",
    "Gated Multi-Kernel CNN"
]

ablation_accuracies = [
    cnn_metrics["Accuracy (%)"],
    gated_metrics["Accuracy (%)"]
]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    ablation_names,
    ablation_accuracies
)

plt.title("Ablation Study: Contribution of Gated Convolution")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=8, ha="right")
plt.grid(axis="y", alpha=0.3)

for bar, accuracy in zip(bars, ablation_accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy:.2f}%",
        ha="center"
    )

save_figure("ablation_comparison.png")


# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

final_y, final_predictions = evaluation_predictions[
    "Gated Multi-Kernel CNN"
]

cm = confusion_matrix(
    final_y,
    final_predictions,
    labels=list(range(len(CLASS_NAMES)))
)

plt.figure(figsize=(9, 8))

plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix - Gated Multi-Kernel CNN")
plt.colorbar(label="Number of Articles")

tick_positions = np.arange(len(CLASS_NAMES))

plt.xticks(
    tick_positions,
    CLASS_NAMES,
    rotation=25,
    ha="right"
)

plt.yticks(
    tick_positions,
    CLASS_NAMES
)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

threshold = cm.max() / 2 if cm.size else 0

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black",
            fontsize=11
        )

save_figure("confusion_matrix.png")


# ============================================================
# 16. CLASSIFICATION REPORT VISUALIZATION
# ============================================================

report = classification_report(
    final_y,
    final_predictions,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

class_report = report_df.loc[
    CLASS_NAMES,
    ["precision", "recall", "f1-score"]
]

plt.figure(figsize=(10, 6))

plt.imshow(
    class_report.values,
    aspect="auto",
    vmin=0,
    vmax=1
)

plt.colorbar(label="Score")

plt.xticks(
    range(3),
    ["Precision", "Recall", "F1-Score"]
)

plt.yticks(
    range(len(CLASS_NAMES)),
    CLASS_NAMES
)

plt.title("Classification Report - Gated Multi-Kernel CNN")
plt.xlabel("Evaluation Metric")
plt.ylabel("News Category")

for i in range(class_report.shape[0]):
    for j in range(class_report.shape[1]):
        plt.text(
            j,
            i,
            f"{class_report.iloc[i, j]:.3f}",
            ha="center",
            va="center",
            fontsize=12
        )

save_figure("classification_report.png")


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PROGRAM 4 EXECUTION COMPLETED")
print("=" * 65)

print("\nNews categories:")
for category in CLASS_NAMES:
    print("-", category)

print("\nExperiments completed:")
print("1. Mean-pooled embedding baseline")
print("2. Multi-kernel 1D CNN")
print("3. Multi-kernel 1D CNN with gated convolution")

print("\nStudent-designed extension:")
print("Gated convolution")

print("\nAblation:")
print("Standard CNN compared with gated CNN")

print("\nAll output files are available in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)
