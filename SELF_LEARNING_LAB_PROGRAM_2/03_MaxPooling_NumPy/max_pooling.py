
import numpy as np
import matplotlib.pyplot as plt


def max_pooling2d(image, pool_size=2, stride=2):
    image = np.array(image)

    image_height, image_width = image.shape

    output_height = (
        (image_height - pool_size) // stride
    ) + 1

    output_width = (
        (image_width - pool_size) // stride
    ) + 1

    output = np.zeros(
        (output_height, output_width),
        dtype=image.dtype
    )

    for i in range(output_height):
        for j in range(output_width):
            region = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]

            output[i, j] = np.max(region)

    return output


image = np.array([
    [1, 3, 2, 4, 5, 6],
    [5, 6, 1, 2, 7, 8],
    [7, 8, 9, 1, 2, 3],
    [2, 4, 6, 8, 1, 5],
    [9, 7, 3, 2, 4, 6],
    [1, 5, 8, 7, 9, 2]
])

print("=" * 50)
print("       NUMPY MAX POOLING")
print("=" * 50)

print("\nOriginal Image:")
print(image)

print("\nExperiment 1: Pool Size 2, Stride 2")
result1 = max_pooling2d(image, 2, 2)
print(result1)
print("Output Shape:", result1.shape)

print("\nExperiment 2: Pool Size 2, Stride 1")
result2 = max_pooling2d(image, 2, 1)
print(result2)
print("Output Shape:", result2.shape)

print("\nExperiment 3: Pool Size 3, Stride 2")
result3 = max_pooling2d(image, 3, 2)
print(result3)
print("Output Shape:", result3.shape)

# Visualize pooling results
fig, axes = plt.subplots(1, 4, figsize=(14, 4))

results = [image, result1, result2, result3]
titles = [
    "Original Image",
    "Pool 2, Stride 2",
    "Pool 2, Stride 1",
    "Pool 3, Stride 2"
]

for ax, result, title in zip(axes, results, titles):
    ax.imshow(result, cmap="viridis")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    "SELF_LEARNING_LAB_PROGRAM_2/03_MaxPooling_NumPy/outputs/max_pooling_results.png"
)
plt.show()

print("\nMax pooling experiments completed.")
