
"""
DEEP LEARNING LAB - CONTINUOUS EVALUATION 3

Topics:
1. CIFAR-10 subset loading
2. Plain CNN
3. Residual CNN
4. Plain vs Residual CNN comparison
5. Data augmentation
6. Batch normalization
7. Pretrained MobileNetV2
8. Frozen feature extraction
9. Partial fine-tuning
10. Feature map visualization
11. Grad-CAM visualization

All generated outputs are saved in the outputs folder.
"""

import os
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 64
CNN_TRAIN_SAMPLES = 1200
CNN_TEST_SAMPLES = 300
TRANSFER_TRAIN_SAMPLES = 800
TRANSFER_TEST_SAMPLES = 200

CNN_EPOCHS = 2
TRANSFER_EPOCHS = 2
NUM_CLASSES = 10
IMAGE_SIZE = 96

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 65)
print("       DEEP LEARNING LAB - CONTINUOUS EVALUATION 3")
print("=" * 65)
print("Device:", DEVICE)
print("Output folder:", OUTPUT_DIR)


def save_plot(filename):
    """Save the current Matplotlib figure in the outputs folder."""
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved:", filename)


# ============================================================
# 2. CIFAR-10 DATASET AND DATA AUGMENTATION
# ============================================================

print("\n[1] Loading CIFAR-10 dataset...")

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
])

train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=test_transform
)

class_names = train_dataset.classes

# Use a reproducible subset
train_indices = list(range(CNN_TRAIN_SAMPLES))
test_indices = list(range(CNN_TEST_SAMPLES))

cnn_train_dataset = Subset(train_dataset, train_indices)
cnn_test_dataset = Subset(test_dataset, test_indices)

train_loader = DataLoader(
    cnn_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    cnn_test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training subset:", len(cnn_train_dataset))
print("Testing subset:", len(cnn_test_dataset))
print("Classes:", class_names)


# ============================================================
# 3. DISPLAY DATA AUGMENTATION EXAMPLES
# ============================================================

print("\n[2] Visualizing data augmentation...")

display_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=1.0)
])

raw_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i in range(5):
    original_image, label = raw_dataset[i]
    augmented_image = display_transform(original_image)

    axes[0, i].imshow(original_image.permute(1, 2, 0))
    axes[0, i].set_title("Original\n" + class_names[label])

    axes[1, i].imshow(augmented_image.permute(1, 2, 0))
    axes[1, i].set_title("Augmented")

    axes[0, i].axis("off")
    axes[1, i].axis("off")

plt.suptitle("CIFAR-10: Original and Augmented Images")
save_plot("augmented_images.png")


# ============================================================
# 4. PLAIN CNN WITH BATCH NORMALIZATION
# ============================================================

class PlainCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ============================================================
# 5. RESIDUAL BLOCK AND RESIDUAL CNN
# ============================================================

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out = out + identity
        return F.relu(out)


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.layer1 = ResidualBlock(32, 32)
        self.layer2 = ResidualBlock(32, 64, stride=2)
        self.layer3 = ResidualBlock(64, 128, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, NUM_CLASSES)

    def forward(self, x):
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


# ============================================================
# 6. TRAINING AND EVALUATION FUNCTIONS
# ============================================================

def train_model(model, loader, epochs, learning_rate=0.001,
                model_name="Model"):
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "train_accuracy": []
    }

    for epoch in range(epochs):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / total
        epoch_accuracy = 100.0 * correct / total

        history["train_loss"].append(epoch_loss)
        history["train_accuracy"].append(epoch_accuracy)

        print(
            f"{model_name} | Epoch {epoch + 1}/{epochs} "
            f"| Loss: {epoch_loss:.4f} "
            f"| Accuracy: {epoch_accuracy:.2f}%"
        )

    return model, history


def evaluate_model(model, loader):
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return total_loss / total, 100.0 * correct / total


# ============================================================
# 7. COMPARE PLAIN CNN AND RESIDUAL CNN
# ============================================================

print("\n[3] Training Plain CNN...")

plain_model, plain_history = train_model(
    PlainCNN(), train_loader, CNN_EPOCHS,
    model_name="Plain CNN"
)

plain_test_loss, plain_test_accuracy = evaluate_model(
    plain_model, test_loader
)

print("\n[4] Training Residual CNN...")

residual_model, residual_history = train_model(
    ResidualCNN(), train_loader, CNN_EPOCHS,
    model_name="Residual CNN"
)

residual_test_loss, residual_test_accuracy = evaluate_model(
    residual_model, test_loader
)

print("\nPlain CNN test accuracy:", round(plain_test_accuracy, 2), "%")
print("Residual CNN test accuracy:", round(residual_test_accuracy, 2), "%")

# Accuracy comparison
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, CNN_EPOCHS + 1),
    plain_history["train_accuracy"],
    marker="o",
    label="Plain CNN"
)
plt.plot(
    range(1, CNN_EPOCHS + 1),
    residual_history["train_accuracy"],
    marker="o",
    label="Residual CNN"
)
plt.xlabel("Epoch")
plt.ylabel("Training Accuracy (%)")
plt.title("Plain CNN vs Residual CNN - Accuracy")
plt.legend()
plt.grid(True)
save_plot("plain_vs_residual_accuracy.png")

# Loss comparison
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, CNN_EPOCHS + 1),
    plain_history["train_loss"],
    marker="o",
    label="Plain CNN"
)
plt.plot(
    range(1, CNN_EPOCHS + 1),
    residual_history["train_loss"],
    marker="o",
    label="Residual CNN"
)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Plain CNN vs Residual CNN - Loss")
plt.legend()
plt.grid(True)
save_plot("plain_vs_residual_loss.png")


# ============================================================
# 8. BATCH NORMALIZATION EXPERIMENT
# ============================================================

print("\n[5] Batch normalization experiment...")

bn_losses = {
    "Plain CNN with BatchNorm": plain_history["train_loss"],
    "Residual CNN with BatchNorm": residual_history["train_loss"]
}

plt.figure(figsize=(8, 5))

for name, losses in bn_losses.items():
    plt.plot(
        range(1, len(losses) + 1),
        losses,
        marker="o",
        label=name
    )

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss with Batch Normalization")
plt.legend()
plt.grid(True)
save_plot("batch_normalization_results.png")


# ============================================================
# 9. PREPARE CIFAR-10 FOR MOBILENETV2
# ============================================================

print("\n[6] Preparing CIFAR-10 subset for pretrained MobileNetV2...")

transfer_train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

transfer_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

transfer_train_base = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transfer_train_transform
)

transfer_test_base = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transfer_test_transform
)

transfer_train_dataset = Subset(
    transfer_train_base,
    list(range(TRANSFER_TRAIN_SAMPLES))
)

transfer_test_dataset = Subset(
    transfer_test_base,
    list(range(TRANSFER_TEST_SAMPLES))
)

transfer_train_loader = DataLoader(
    transfer_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

transfer_test_loader = DataLoader(
    transfer_test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 10. LOAD PRETRAINED MOBILENETV2
# ============================================================

print("\n[7] Loading pretrained MobileNetV2...")

weights = models.MobileNet_V2_Weights.DEFAULT
mobilenet = models.mobilenet_v2(weights=weights)

# Replace final classifier for CIFAR-10's 10 classes
in_features = mobilenet.classifier[1].in_features
mobilenet.classifier[1] = nn.Linear(in_features, NUM_CLASSES)


# ============================================================
# 11. FROZEN FEATURE EXTRACTION
# ============================================================

print("\n[8] Frozen feature extraction...")

frozen_model = copy.deepcopy(mobilenet)

for parameter in frozen_model.features.parameters():
    parameter.requires_grad = False

frozen_model, frozen_history = train_model(
    frozen_model,
    transfer_train_loader,
    TRANSFER_EPOCHS,
    learning_rate=0.001,
    model_name="Frozen MobileNetV2"
)

frozen_test_loss, frozen_test_accuracy = evaluate_model(
    frozen_model, transfer_test_loader
)

print("Frozen model test accuracy:",
      round(frozen_test_accuracy, 2), "%")


# ============================================================
# 12. PARTIAL FINE-TUNING
# ============================================================

print("\n[9] Partial fine-tuning...")

finetuned_model = copy.deepcopy(mobilenet)

# Freeze all feature layers first
for parameter in finetuned_model.features.parameters():
    parameter.requires_grad = False

# Unfreeze only the final feature blocks
for parameter in finetuned_model.features[-2:].parameters():
    parameter.requires_grad = True

finetuned_model, finetuned_history = train_model(
    finetuned_model,
    transfer_train_loader,
    TRANSFER_EPOCHS,
    learning_rate=0.0001,
    model_name="Partial Fine-Tuning"
)

finetuned_test_loss, finetuned_test_accuracy = evaluate_model(
    finetuned_model, transfer_test_loader
)

print("Fine-tuned model test accuracy:",
      round(finetuned_test_accuracy, 2), "%")

# Compare transfer learning methods
plt.figure(figsize=(7, 5))

plt.bar(
    ["Frozen Feature\nExtraction", "Partial\nFine-Tuning"],
    [frozen_test_accuracy, finetuned_test_accuracy]
)

plt.ylabel("Test Accuracy (%)")
plt.title("MobileNetV2: Frozen vs Partial Fine-Tuning")
plt.ylim(0, 100)
save_plot("frozen_vs_finetuned.png")


# ============================================================
# 13. FEATURE MAP VISUALIZATION
# ============================================================

print("\n[10] Visualizing CNN feature maps...")

residual_model.eval()

feature_maps = {}

def feature_hook(module, input_data, output_data):
    feature_maps["maps"] = output_data.detach().cpu()


hook = residual_model.layer1.register_forward_hook(feature_hook)

sample_images, sample_labels = next(iter(test_loader))

with torch.no_grad():
    residual_model(sample_images[:1].to(DEVICE))

hook.remove()

maps = feature_maps["maps"][0]

number_of_maps = min(16, maps.shape[0])

fig, axes = plt.subplots(4, 4, figsize=(10, 10))

for i, ax in enumerate(axes.flat):
    if i < number_of_maps:
        ax.imshow(maps[i], cmap="viridis")
        ax.set_title(f"Feature Map {i + 1}")
    ax.axis("off")

plt.suptitle("Residual CNN - Intermediate Feature Maps")
save_plot("feature_maps.png")


# ============================================================
# 14. GRAD-CAM VISUALIZATION
# ============================================================

print("\n[11] Generating Grad-CAM visualization...")

gradcam_model = finetuned_model.to(DEVICE)
gradcam_model.eval()

activations = {}
gradients = {}


def activation_hook(module, input_data, output_data):
    activations["value"] = output_data


def gradient_hook(module, grad_input, grad_output):
    gradients["value"] = grad_output[0]


target_layer = gradcam_model.features[-1]

forward_handle = target_layer.register_forward_hook(activation_hook)
backward_handle = target_layer.register_full_backward_hook(gradient_hook)

images, labels = next(iter(transfer_test_loader))
input_image = images[0:1].to(DEVICE)
true_label = labels[0].item()

gradcam_model.zero_grad()

output = gradcam_model(input_image)
predicted_class = output.argmax(dim=1).item()

gradcam_model.zero_grad()
output[0, predicted_class].backward()

feature_activation = activations["value"].detach()
feature_gradient = gradients["value"].detach()

weights_cam = feature_gradient.mean(dim=(2, 3), keepdim=True)

cam = (weights_cam * feature_activation).sum(dim=1, keepdim=True)
cam = F.relu(cam)

cam = F.interpolate(
    cam,
    size=(IMAGE_SIZE, IMAGE_SIZE),
    mode="bilinear",
    align_corners=False
)

cam = cam[0, 0].cpu().numpy()

if cam.max() > cam.min():
    cam = (cam - cam.min()) / (cam.max() - cam.min())
else:
    cam = np.zeros_like(cam)

# Undo ImageNet normalization for display
display_image = input_image[0].detach().cpu().permute(1, 2, 0).numpy()
display_image = display_image * np.array([0.229, 0.224, 0.225])
display_image = display_image + np.array([0.485, 0.456, 0.406])
display_image = np.clip(display_image, 0, 1)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(display_image)
axes[0].set_title("Original Image")

axes[1].imshow(cam, cmap="jet")
axes[1].set_title("Grad-CAM Heatmap")

axes[2].imshow(display_image)
axes[2].imshow(cam, cmap="jet", alpha=0.4)
axes[2].set_title("Grad-CAM Overlay")

for ax in axes:
    ax.axis("off")

plt.suptitle(
    f"True: {class_names[true_label]} | "
    f"Predicted: {class_names[predicted_class]}"
)

forward_handle.remove()
backward_handle.remove()

save_plot("gradcam_visualization.png")


# ============================================================
# 15. SAVE ALL EXPERIMENT RESULTS
# ============================================================

print("\n[12] Saving final results...")

results = pd.DataFrame([
    {
        "Model": "Plain CNN",
        "Test Loss": plain_test_loss,
        "Test Accuracy": plain_test_accuracy
    },
    {
        "Model": "Residual CNN",
        "Test Loss": residual_test_loss,
        "Test Accuracy": residual_test_accuracy
    },
    {
        "Model": "MobileNetV2 - Frozen",
        "Test Loss": frozen_test_loss,
        "Test Accuracy": frozen_test_accuracy
    },
    {
        "Model": "MobileNetV2 - Partial Fine-Tuning",
        "Test Loss": finetuned_test_loss,
        "Test Accuracy": finetuned_test_accuracy
    }
])

csv_path = os.path.join(OUTPUT_DIR, "results.csv")
results.to_csv(csv_path, index=False)

print("\nFINAL MODEL COMPARISON")
print(results.to_string(index=False))

print("\nResults saved:", csv_path)

print("\n" + "=" * 65)
print("CE3 IMPLEMENTATION COMPLETED")
print("All graphs and results are saved in the outputs folder.")
print("=" * 65)
