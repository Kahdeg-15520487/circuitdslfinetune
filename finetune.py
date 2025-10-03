import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, cast_mixed_precision_params
from datasets import load_dataset

# --------------------------
# 1. Model + Tokenizer
# --------------------------
model_name = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --------------------------
# 2. Dataset (load multiple files)
# --------------------------
data_files = {
    "train": [f"ft_{i}.json" for i in range(1, 2)],
    "validation": [f"verify_{i}.json" for i in range(1, 2)]
}
dataset = load_dataset("json", data_files=data_files)

# --------------------------
# 3. Preprocess function with masked labels
# --------------------------
def preprocess(examples):
    prompts = []
    full_texts = []
    for ins, inp, out in zip(examples["instruction"], examples["input"], examples["output"]):
        prompt = f"### Instruction:\n{ins}\n\n### Input:\n{inp}\n\n### Output:\n"
        full = prompt + out
        prompts.append(prompt)
        full_texts.append(full)

    tokenized_prompt = tokenizer(
        prompts, truncation=True, padding="max_length", max_length=512
    )
    tokenized_full = tokenizer(
        full_texts, truncation=True, padding="max_length", max_length=512
    )

    input_ids = tokenized_full["input_ids"]
    attention_mask = tokenized_full["attention_mask"]

    labels = []
    for prompt_ids, full_ids in zip(tokenized_prompt["input_ids"], input_ids):
        # count non-pad tokens in prompt (approximate prompt length)
        prompt_len = sum(1 for t in prompt_ids if t != tokenizer.pad_token_id)
        # create label list: -100 for prompt part, then full_ids for output part
        lbl = [-100] * prompt_len + full_ids[prompt_len:]
        # truncate or pad to length
        lbl = lbl[: len(full_ids)]
        # if shorter, pad with -100
        if len(lbl) < len(full_ids):
            lbl = lbl + [-100] * (len(full_ids) - len(lbl))
        labels.append(lbl)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

tokenized = dataset.map(
    preprocess, batched=True, remove_columns=dataset["train"].column_names
)

# --------------------------
# 4. Model with LoRA
# --------------------------
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
    device_map="auto"
)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# Ensure LoRA parameters are trainable
print("Trainable parameters (should show LoRA adapters):")
for name, param in model.named_parameters():
    if param.requires_grad:
        print("  ", name)

# Cast to mixed precision / FP16
cast_mixed_precision_params(model, dtype=torch.float16)

# If using gradient checkpointing later: enable input grads
if hasattr(model, "enable_input_require_grads"):
    model.enable_input_require_grads()

model.train()

# --------------------------
# 5. Training Arguments
# --------------------------
training_args = TrainingArguments(
    output_dir="./qwen-circuit-out",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    save_steps=500,
    eval_strategy="steps",
    eval_steps=200,
    fp16=True,
    gradient_checkpointing=False,
    save_total_limit=2
)

# --------------------------
# 6. Trainer setup
# --------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    tokenizer=tokenizer
)

# --------------------------
# 7. Train & Save
# --------------------------
if __name__ == "__main__":
    trainer.train()
    model.save_pretrained("./qwen-circuit-out/final")
    tokenizer.save_pretrained("./qwen-circuit-out/final")
