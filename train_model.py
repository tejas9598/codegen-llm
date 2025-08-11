from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from transformers import PreTrainedTokenizerFast, TextDataset
import os

# Paths
model_config_path = "./config/config.json"
tokenizer_path = "./tokenizer"
train_file = "train.txt"
val_file = "val.txt"
output_dir = "./codegen-model"

# Load tokenizer
tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)

# Load config & model
config = GPT2Config.from_json_file(model_config_path)
model = GPT2LMHeadModel(config)

# Dataset loader
def load_dataset(file_path, tokenizer):
    return TextDataset(
        tokenizer=tokenizer,
        file_path=file_path,
        block_size=512
    )

train_dataset = load_dataset(train_file, tokenizer)
val_dataset = load_dataset(val_file, tokenizer)

# Data collator for dynamic padding
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=False
)

# Training setup
training_args = TrainingArguments(
    output_dir=output_dir,
    overwrite_output_dir=True,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    evaluation_strategy="steps",
    eval_steps=500,
    logging_steps=100,
    save_steps=1000,
    save_total_limit=2,
    num_train_epochs=3,
    learning_rate=5e-4,
    weight_decay=0.01,
    fp16=True,
    logging_dir="./logs",
    report_to="none"  # disable wandb/tensorboard unless needed
)

# Trainer init
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator
)

# Train
trainer.train()

# Save final model
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)

print("✅ Model training complete and saved to:", output_dir)
