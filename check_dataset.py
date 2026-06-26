import os

dataset_path = "dataset"
dirs = ['ang', 'ben', 'kiki', 'lima', 'sarchu', 'swati']

print("Dataset distribution:")
print("=" * 40)
for d in dirs:
    folder = os.path.join(dataset_path, d)
    if os.path.exists(folder):
        count = len(os.listdir(folder))
        print(f"{d:10s}: {count:4d} images")
    else:
        print(f"{d:10s}: NOT FOUND")