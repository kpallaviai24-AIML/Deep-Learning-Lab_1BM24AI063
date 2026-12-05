
import torch
import torch.nn as nn


class CIFAR10CNN(nn.Module):

    def __init__(self):
        super(CIFAR10CNN, self).__init__()

        # First convolution block
        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, padding=1
        )

        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        # Second convolution block
        self.conv2 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        # Third convolution block
        self.conv3 = nn.Conv2d(
            64, 128, kernel_size=3, padding=1
        )

        self.relu3 = nn.ReLU()

        # Fully connected layers
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.relu3(x)

        x = x.view(x.size(0), -1)

        x = self.fc1(x)
        x = self.relu4(x)
        x = self.dropout(x)

        x = self.fc2(x)

        return x


if __name__ == "__main__":

    model = CIFAR10CNN()

    sample_input = torch.randn(1, 3, 32, 32)

    output = model(sample_input)

    print("CNN Model Architecture:")
    print(model)

    print("\nInput Shape:", sample_input.shape)
    print("Output Shape:", output.shape)

    print("\nModel testing completed.")
