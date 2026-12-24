import math, os, sys
from pathlib import Path
from pypdf import PdfReader
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from sentence_transformers import SentenceTransformer
from mlx_lm import load, stream_generate

MODEL = "lmstudio-community/Qwen3.5-4B-MLX-4bit"
FOLDER = Path.home() / "Desktop" / "ai-notes"
console = Console()
model, tokenizer = load(MODEL, adapter_path=os.environ.get("AEYE_ADAPTER"))
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
history = []

def read_file(file):   # get the text out of one file
    if file.suffix.lower() == ".pdf":
        try:
            return "\n".join(p.extract_text() or "" for p in PdfReader(file).pages)
        except Exception as error:
            print(f"Couldn't read {file.name}: {error}")
            return ""
    return file.read_text(errors="ignore")

def build_index(size=800, overlap=150):   # cut files into overlapping chunks
    names, chunks = [], []
    for file in sorted(FOLDER.rglob("*")):
        if file.is_file() and file.suffix.lower() in {".txt", ".md", ".pdf"}:
            text = read_file(file).strip()
            if not text:
                continue
            names.append(file.name)
            for start in range(0, len(text), size - overlap):
                chunks.append(f"[{file.name}] {text[start:start + size]}")
    vectors = embedder.encode(chunks, normalize_embeddings=True) if chunks else None
    return names, chunks, vectors

def search(question, top=4):   # find the chunks closest in meaning
    if vectors is None:
        return ""
    query = embedder.encode(question, normalize_embeddings=True)
    scores = vectors @ query   # higher score = closer match
    best = scores.argsort()[::-1][:top]
    return "\n\n".join(chunks[i] for i in best)

def show_prompt(question):   # replace the typed line with a box
    lines = math.ceil((len(question) + 2) / console.width)
    sys.stdout.write("\033[F\033[K" * lines)
    console.print(Panel(Text(question), title="You",
                        title_align="left", border_style="cyan"))

names, chunks, vectors = build_index()
print(f"Files indexed: {names or 'none'} ({len(chunks)} chunks)")

while True:
    question = input("\n> ").strip()   # empty line quits
    if not question:
        break
    show_prompt(question)

    system = (
        "Your name is Aeye. You are a helpful assistant. Answer any question normally.\n"
        "Below are excerpts from the user's files. Use them only if relevant, "
        "and mention the file name when you do.\n"
        f"Files: {', '.join(names) or 'none'}\n\n{search(question)}"
    )
    user = {"role": "user", "content": question}
    messages = [{"role": "system", "content": system}] + history[-6:] + [user]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False
    )

    console.print("Aeye:", style="bold green")
    answer = ""
    for part in stream_generate(model, tokenizer, prompt=prompt, max_tokens=2048):
        print(part.text, end="", flush=True)
        answer += part.text
    print()
    history += [user, {"role": "assistant", "content": answer}]
