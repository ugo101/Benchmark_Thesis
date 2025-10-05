import os

def generate_tree(directory, prefix=""):
    entries = sorted(os.listdir(directory))
    for index, entry in enumerate(entries):
        if entry == ".git":  # Skip the .git folder
            continue
        elif entry == ".venv":  # Skip the .git folder
            continue
        elif entry == "__pycache__":  # Skip the .git folder
            continue
        path = os.path.join(directory, entry)
        connector = "└── " if index == len(entries) - 1 else "├── "
        print(f"{prefix}{connector}{entry}")
        if os.path.isdir(path):
            new_prefix = "    " if index == len(entries) - 1 else "│   "
            generate_tree(path, prefix + new_prefix)

# Replace 'your_directory' with the path you want to inspect
directory_to_scan = "/Users/ugomunzi/Documents/Projects/Benchmark_Thesis"
print(directory_to_scan)
generate_tree(directory_to_scan)
