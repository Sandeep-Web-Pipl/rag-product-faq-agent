"""
RAG pipeline over Helios product FAQ.

Primary  : Claude API generates a grounded answer from retrieved FAQ chunks.
Fallback : Direct concatenation of top-K retrieved FAQ answers (no deps needed).

Input  : test_inputs.json  — plain string array OR [{id, input:{question}}]
Output : results.json      — [{id, output:{answer, sources}}]
"""

import json, os, re, sys
from pathlib import Path

MODEL        = os.getenv("ANTHROPIC_MODEL",  "claude-3-5-haiku-20241022")
MAX_TOKENS   = 512
INPUT_FILE   = Path(os.getenv("INPUT_FILE",  "test_inputs.json"))
OUTPUT_FILE  = Path(os.getenv("OUTPUT_FILE", "results.json"))
DATASET_FILE = Path(os.getenv("DATASET_FILE","dataset.json"))
TOP_K        = int(os.getenv("TOP_K", "3"))

STOPWORDS = {
    "a","an","the","is","are","was","were","can","i","do","how","what",
    "will","my","we","why","who","where","and","or","for","to","in","of",
    "be","it","this","that","if","not","so","by","on","at","as","but",
    "with","from","have","has","their","they","you","your","me","us","our",
    "does","would","should","could","which","when","its","also","any","all",
}

SUFFIXES = ("ing", "tion", "tions", "ed", "er", "ers", "s", "es")

def stem(word: str) -> str:
    """Minimal suffix stripping for English."""
    for suf in SUFFIXES:
        if len(word) > len(suf) + 3 and word.endswith(suf):
            return word[: -len(suf)]
    return word

def tokenize(text: str) -> list:
    return [stem(t) for t in re.findall(r"[a-z]+", text.lower())]

def build_index(faq: list) -> list:
    indexed = []
    for entry in faq:
        combined = " ".join([
            entry.get("question", ""),
            entry.get("answer", ""),
            entry.get("category", ""),
        ])
        indexed.append({
            **entry,
            "_tokens":     set(tokenize(combined)),
            "_cat_tokens": set(tokenize(entry.get("category", ""))),
        })
    return indexed

def retrieve(query: str, index: list, k: int = TOP_K) -> list:
    q_tokens = [t for t in tokenize(query) if t not in STOPWORDS]
    q_set = set(q_tokens)
    if not q_set:
        return index[:k]
    scores = []
    for entry in index:
        overlap  = sum(1 for t in q_set if t in entry["_tokens"])
        cat_hit  = sum(2 for t in q_set if t in entry["_cat_tokens"])
        scores.append((overlap + cat_hit, entry))
    scores.sort(key=lambda x: -x[0])
    return [e for s, e in scores[:k] if s > 0] or [index[0]]

# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful Helios product support assistant. "
    "Answer the user's question using ONLY the FAQ excerpts provided. "
    "Be concise and accurate. If the excerpts do not contain enough information, "
    "say so rather than guessing."
)

def build_user_prompt(question: str, hits: list) -> str:
    excerpts = "\n\n".join(
        f"[{h['id']} | {h['category']}]\nQ: {h['question']}\nA: {h['answer']}"
        for h in hits
    )
    return f"FAQ excerpts:\n{excerpts}\n\nUser question: {question}"

def call_claude(question: str, hits: list) -> str:
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("anthropic not installed")
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_prompt(question, hits)}],
    )
    return msg.content[0].text.strip()

def synthesize_fallback(hits: list) -> str:
    seen, parts = set(), []
    for h in hits:
        ans = h["answer"].strip()
        if ans not in seen:
            seen.add(ans)
            parts.append(ans)
    return " ".join(parts)

# ---------------------------------------------------------------------------
def load_inputs(path: Path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list) and raw and isinstance(raw[0], str):
        return [{"id": str(i + 1), "question": q} for i, q in enumerate(raw)]
    items = []
    for item in raw:
        q = item.get("input", {})
        question = (
            q.get("question") or q.get("query") or q.get("text")
            if isinstance(q, dict) else str(q)
        )
        items.append({"id": item.get("id", str(len(items) + 1)), "question": question})
    return items

def main():
    if not INPUT_FILE.exists():
        print(f"ERROR: {INPUT_FILE} not found.", file=sys.stderr); sys.exit(1)
    if not DATASET_FILE.exists():
        print(f"ERROR: {DATASET_FILE} not found.", file=sys.stderr); sys.exit(1)

    with open(DATASET_FILE, encoding="utf-8") as f:
        faq = json.load(f)
    index = build_index(faq)
    inputs = load_inputs(INPUT_FILE)
    api = bool(os.environ.get("ANTHROPIC_API_KEY"))

    print(f"RAG Agent  model={MODEL}  api={'yes' if api else 'no (fallback)'}  faq={len(faq)}")
    print(f"Processing {len(inputs)} questions\n")

    results = []
    for item in inputs:
        qid, question = item["id"], item["question"]
        hits = retrieve(question, index, TOP_K)
        print(f"  [{qid}] {question[:65]}...", end=" ", flush=True)

        answer = None
        if api:
            try:
                answer = call_claude(question, hits)
                print("API OK")
            except Exception as exc:
                print(f"API FAIL ({exc}) -> fallback")

        if answer is None:
            answer = synthesize_fallback(hits)
            if not api:
                print("FALLBACK")

        results.append({"id": qid, "output": {"answer": answer, "sources": [h["id"] for h in hits]}})

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDone. {len(results)} answers -> {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
