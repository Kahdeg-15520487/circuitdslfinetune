import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
    return tokenizer, model

def generate_dsl(tokenizer, model, instruction: str, expr: str, max_new_tokens: int = 200):
    prompt = (
        "### Instruction:\n"
        f"{instruction}\n\n"
        "### Input:\n"
        f"{expr}\n\n"
        "### Output:\n"
    )

    # Do *not* pass device argument to pipeline, since model is already placed
    gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )

    output = gen(prompt)[0]["generated_text"]
    return output

if __name__ == "__main__":
    model_path = "./qwen-circuit-out/final"
    tokenizer, model = load_model(model_path)

    expr="xor(and(a,b),or(a,c))"

    generated = generate_dsl(
        tokenizer,
        model,
        instruction="Convert the logical expression into DSL",
        expr=expr,
        max_new_tokens=300
    )
    print("Expression:", expr)
    print("Generated DSL:\n", generated)
    print("==========\n")
