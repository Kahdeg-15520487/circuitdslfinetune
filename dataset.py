import json
import random
import subprocess

# Example synthesizer (replace with your real one)
def synthesizer(expr: str) -> str:
    path = r"C:\Users\mnguyen\Documents\workspace\calced\CircuitSimulator\bin\Debug\net8.0\CircuitSimulator.exe"
    result = subprocess.run([path, f"--synthesize={expr}"], capture_output=True, text=True)
    return result.stdout

# Operators and variables
OPS = ["and", "or", "xor", "nand", "xnor"]
VARS = ["a", "b", "c", "d"]

def random_expr(depth=0, max_depth=3):
    """Recursively generate a random logical expression."""
    # Add NOT operator sometimes (unary)
    if depth > 0 and random.random() < 0.2:
        return f"not({random_expr(depth+1, max_depth)})"

    # Base case: variable
    if depth >= max_depth:
        return random.choice(VARS)

    # Binary operator
    op = random.choice(OPS)
    left = random_expr(depth+1, max_depth)
    right = random_expr(depth+1, max_depth)
    return f"{op}({left},{right})"

def generate_dataset(n=1000, max_depth=3, out_file="circuit_dsl.json"):
    data = []
    for i in range(n):
        expr = random_expr(max_depth=max_depth)
        dsl = synthesizer(expr)
        print(expr)
        print(dsl)

        example = {
            "instruction": f"Convert the logical expression into DSL",
            "input": expr,
            "output": dsl
        }
        data.append(example)

    with open(out_file, "w") as f:
        json.dump(data, f, indent=2)

    print(f"✅ Generated {n} examples and saved to {out_file}")

if __name__ == "__main__":
    generate_dataset(n=20, max_depth=3)
