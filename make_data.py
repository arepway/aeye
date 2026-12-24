import json 
examples = [   # (question, the answer style you want) - replace with your own
    ("What is an API?", "Simple version: it's a waiter between two programs."),
    ("What is Python?", "Simple version: it's a readable language for giving computers instructions."),
    ("What is RAG?", "Simple version: it's an open-book exam for AI."),
    ("What is a GPU?", "Simple version: it's a team doing many small sums at once."),
    ("What is a token?", "Simple version: it's a small chunk of text the AI reads."),
    ("What is Git?", "Simple version: it's save points for your code."),
    ("What is HTML?", "Simple version: it's the skeleton of a web page."),
    ("What is CSS?", "Simple version: it's the clothes of a web page."),
    ("What is a loop?", "Simple version: it's repeating steps without rewriting them."),
    ("What is a bug?", "Simple version: it's a mistake that makes code misbehave."),
]

def save(path, rows):
    with open(path, "w") as f:
        for q, a in rows:
            chat = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            f.write(json.dumps({"messages": chat}) + "\n")

save("data/train.jsonl", examples[:8])
save("data/valid.jsonl", examples[8:])
