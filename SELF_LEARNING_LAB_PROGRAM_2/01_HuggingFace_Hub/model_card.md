
# CIFAR-10 Image Classification Model

## Model Name
Basic CNN for CIFAR-10 Classification

## Model Description
This model is a Convolutional Neural Network (CNN)
developed using PyTorch to classify images into
10 different categories.

## Dataset
CIFAR-10 dataset.

The dataset contains:
- 60,000 colour images
- 50,000 training images
- 10,000 testing images
- Image size: 32 x 32 pixels
- Number of classes: 10

## Classes
1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

## Model Architecture
- Convolution Layer 1: 32 filters
- ReLU Activation
- Max Pooling
- Convolution Layer 2: 64 filters
- ReLU Activation
- Max Pooling
- Convolution Layer 3: 128 filters
- Fully Connected Layer
- Dropout
- Output Layer: 10 classes

## Training Details
- Framework: PyTorch
- Optimizer: Adam
- Loss Function: Cross Entropy Loss
- Epochs: 5
- Batch Size: 64
- Learning Rate: 0.001

## Intended Use
Image classification and educational experiments
with convolutional neural networks.

## Limitations
- The model is trained on CIFAR-10 only.
- It may not classify images outside the dataset accurately.
- Accuracy depends on training conditions and hardware.

## Ethical Considerations
This model is intended for educational purposes.
It should not be used for high-risk decisions.

## Evaluation
The model is evaluated using the CIFAR-10 test dataset.
The actual test accuracy is reported after evaluation.
