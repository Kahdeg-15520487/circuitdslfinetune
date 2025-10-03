import torch
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel

# --------------------------
# 1. Load model + tokenizer via Unsloth (full weights training)
# --------------------------
model_name = "Qwen/Qwen3-0.6B"
max_seq_length = 512

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=False  # full-precision weights
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --------------------------
# 2. Dataset setup
# --------------------------
data_files = {
    "train": ["ft_1.json"],        # adjust to your training files
    "validation": ["verify_1.json"]  # adjust to your validation files
}
dataset = load_dataset("json", data_files=data_files)

# Preprocess & mask labels: only full text (prompt + output) training
def preprocess(example):
    prompt = (
        "### Instruction:\n" + example["instruction"] +
        "\n\n### Input:\n" + example["input"] +
        "\n\n### Output:\n"
    )
    full = prompt + example["output"]
    return {"text": full}

def tokenize_and_label(batch):
    tokenized = tokenizer(
        batch["text"], truncation=True, padding="max_length", max_length=max_seq_length
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

dataset = dataset.map(preprocess, batched=False)
dataset = dataset.map(tokenize_and_label, batched=True, remove_columns=dataset["train"].column_names)

# --------------------------
# 3. Training arguments
# --------------------------
training_args = TrainingArguments(
    output_dir="./qwen_unsloth_full",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,       # full finetune often uses lower LR
    num_train_epochs=3,
    fp16=True,
    logging_steps=10,
    save_steps=500,
    evaluation_strategy="steps",
    eval_steps=200,
    save_total_limit=2,
    report_to="none"
)

# --------------------------
# 4. Use TRL’s SFTTrainer
# --------------------------
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    args=training_args
)

# --------------------------
# 5. Train & Save
# --------------------------
if __name__ == "__main__":
    trainer.train()
    model.save_pretrained("./qwen_unsloth_full/final")
    tokenizer.save_pretrained("./qwen_unsloth_full/final")
