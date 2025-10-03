# pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
# pip install bitsandbytes datasets

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel

# --------------------------
# 1. Model + Tokenizer (full finetuning, no LoRA)
# --------------------------
max_seq_length = 512
model_name = "Qwen/Qwen2.5-0.5B"  # direct finetuning on full model (choose size carefully!)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=None,        # auto bf16/fp16
    load_in_4bit=False # full precision weights (set True if you want QLoRA, but that’s LoRA again)
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --------------------------
# 2. Dataset (multiple files)
# --------------------------
data_files = {
    "train": [f"ft_{i}.json" for i in range(1, 2)],
    "validation": [f"verify_{i}.json" for i in range(1, 2)]
}
dataset = load_dataset("json", data_files=data_files)

# --------------------------
# 3. Preprocessing
# --------------------------
def format_example(example):
    instruction = example["instruction"]
    input_text  = example["input"]
    output_text = example["output"]

    prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Output:
"""
    return {"text": prompt + output_text}

dataset = dataset.map(format_example)

# --------------------------
# 4. Training (all parameters trainable)
# --------------------------
trainer = FastLanguageModel.get_trainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    output_dir="./qwen-unsloth-out-full",
    batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,   # usually LOWER LR than LoRA
    num_train_epochs=3,
    logging_steps=10,
    save_steps=500,
    eval_steps=200,
    save_total_limit=2,
    fp16=True,
)

# --------------------------
# 5. Train & Save
# --------------------------
if __name__ == "__main__":
    trainer.train()
    model.save_pretrained("./qwen-unsloth-out-full/final")
    tokenizer.save_pretrained("./qwen-unsloth-out-full/final")
