from tokenizers import ByteLevelBPETokenizer
from pathlib import Path

# Paths
data_file = "train.txt"
output_dir = "tokenizer"

# Create the tokenizer
tokenizer = ByteLevelBPETokenizer()

# Train tokenizer on the training text file
tokenizer.train(
    files=[data_file],
    vocab_size=16_000,
    min_frequency=2,
    special_tokens=[
        "<s>", "<pad>", "</s>", "<unk>", "<mask>",
        "### Instruction:", "### Input:", "### Response:"
    ]
)

# Save tokenizer files
Path(output_dir).mkdir(exist_ok=True)
tokenizer.save_model(output_dir)

print(f"✅ Tokenizer trained and saved to `{output_dir}/`")
