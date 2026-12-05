
from huggingface_hub import HfApi

print("=" * 55)
print("       INTRODUCTION TO HUGGING FACE HUB")
print("=" * 55)

api = HfApi()

# Display popular machine learning models
print("\n1. POPULAR HUGGING FACE MODELS")
print("-" * 55)

try:
    models = api.list_models(
        sort="downloads",
        limit=5
    )

    for i, model in enumerate(models, start=1):
        print(f"{i}. {model.id}")

except Exception as error:
    print("Unable to fetch models:", error)

# Display popular datasets
print("\n2. POPULAR HUGGING FACE DATASETS")
print("-" * 55)

try:
    datasets = api.list_datasets(
        sort="downloads",
        limit=5
    )

    for i, dataset in enumerate(datasets, start=1):
        print(f"{i}. {dataset.id}")

except Exception as error:
    print("Unable to fetch datasets:", error)

print("\nHugging Face Hub introduction completed.")
