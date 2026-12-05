
import numpy as np
import matplotlib.pyplot as plt


def convolution2d(image, kernel, stride=1, padding=0):
    image = np.array(image, dtype=float)
    kernel = np.array(kernel, dtype=float)

    if padding > 0:
        image = np.pad(
            image,
            ((padding, padding), (padding, padding)),
            mode="constant"
        )

    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape

    output_height = (
        (image_height - kernel_height) // stride
    ) + 1

    output_width = (
        (image_width - kernel_width) // stride
    ) + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            region = image[
                i * stride:i * stride + kernel_height,
                j * stride:j * stride + kernel_width
            ]

            output[i, j] = np.sum(region * kernel)

    return output


image = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
])

kernel_3x3 = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

kernel_2x2 = np.array([
    [1, 1],
    [1, 1]
])

print("=" * 50)
print("       NUMPY CONVOLUTION")
print("=" * 50)

print("\nOriginal Image:")
print(image)

print("\nExperiment 1: Kernel 3x3, Stride 1, Padding 0")
result1 = convolution2d(image, kernel_3x3, 1, 0)
print(result1)
print("Output Shape:", result1.shape)

print("\nExperiment 2: Kernel 3x3, Stride 2, Padding 0")
result2 = convolution2d(image, kernel_3x3, 2, 0)
print(result2)
print("Output Shape:", result2.shape)

print("\nExperiment 3: Kernel 3x3, Stride 1, Padding 1")
result3 = convolution2d(image, kernel_3x3, 1, 1)
print(result3)
print("Output Shape:", result3.shape)

print("\nExperiment 4: Kernel 2x2, Stride 1, Padding 0")
result4 = convolution2d(image, kernel_2x2, 1, 0)
print(result4)
print("Output Shape:", result4.shape)

# Visualize the results
fig, axes = plt.subplots(1, 4, figsize=(14, 4))

results = [result1, result2, result3, result4]
titles = [
    "3x3, S=1, P=0",
    "3x3, S=2, P=0",
    "3x3, S=1, P=1",
    "2x2, S=1, P=0"
]

for ax, result, title in zip(axes, results, titles):
    ax.imshow(result, cmap="viridis")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    "SELF_LEARNING_LAB_PROGRAM_2/02_Convolution_NumPy/outputs/convolution_results.png"
)
plt.show()

print("\nConvolution experiments completed.")
