
import os
import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import CIFAR10CNN


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "cifar10_cnn.pth"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. Run train.py first."
    )

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

classes = test_dataset.classes

model = CIFAR10CNN().to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()

criterion = nn.CrossEntropyLoss()

total_loss = 0.0
correct = 0
total = 0

class_correct = [0] * 10
class_total = [0] * 10

print("=" * 55)
print("       CIFAR-10 MODEL EVALUATION")
print("=" * 55)

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        total_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        for i in range(labels.size(0)):

            label = labels[i].item()
            prediction = predicted[i].item()

            class_total[label] += 1

            if prediction == label:
                class_correct[label] += 1

average_loss = total_loss / len(test_loader)

accuracy = 100 * correct / total

print("\nTest Loss:", round(average_loss, 4))
print("Overall Test Accuracy:", round(accuracy, 2), "%")

print("\nClass-wise Accuracy:")

for i in range(10):

    if class_total[i] > 0:

        class_accuracy = (
            100 * class_correct[i] / class_total[i]
        )

        print(
            f"{classes[i]}: {class_accuracy:.2f}%"
        )

print("\nEvaluation completed.")
