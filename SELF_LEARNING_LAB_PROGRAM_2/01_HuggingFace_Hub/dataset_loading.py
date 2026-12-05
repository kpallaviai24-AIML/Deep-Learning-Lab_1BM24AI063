
from datasets import load_dataset

print("=" * 55)
print("       HUGGING FACE DATASET LOADING")
print("=" * 55)

# Load Rotten Tomatoes movie review dataset
dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes")

# Display dataset information
print("\n1. DATASET INFORMATION")
print(dataset)

# Display available splits
print("\n2. AVAILABLE DATASET SPLITS")
print(dataset.keys())

# Display number of records
print("\n3. NUMBER OF RECORDS")

for split_name in dataset.keys():
    print(split_name, ":", len(dataset[split_name]))

# Display dataset features
print("\n4. DATASET FEATURES")
print(dataset["train"].features)

# Display first five training examples
print("\n5. FIRST FIVE TRAINING EXAMPLES")

for i in range(5):
    sample = dataset["train"][i]

    print("\nReview:", sample["text"])
    print("Sentiment:", sample["label"])

    if sample["label"] == 0:
        print("Meaning: Negative")
    else:
        print("Meaning: Positive")

print("\nDataset loading completed.")
