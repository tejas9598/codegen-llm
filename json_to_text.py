import json

# Load your combined JSON file
with open("combined_dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Split ratio
train_split = 0.9
split_index = int(len(data) * train_split)

# Format samples
def format_sample(example):
    instruction = example.get("instruction", "").strip()
    input_text = example.get("input", "").strip()
    output = example.get("output", "").strip()
    return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}\n\n"

# Format and save train.txt
with open("train.txt", "w", encoding="utf-8") as train_file:
    for example in data[:split_index]:
        formatted = format_sample(example)
        train_file.write(formatted)

# Format and save val.txt
with open("val.txt", "w", encoding="utf-8") as val_file:
    for example in data[split_index:]:
        formatted = format_sample(example)
        val_file.write(formatted)

print(f"✅ Done! Saved {split_index} training samples and {len(data) - split_index} validation samples.")
