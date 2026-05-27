"""
RAG pipeline over Helios product FAQ.
Primary  : Claude API generates a grounded answer from retrieved FAQ chunks.
Fallback : Direct concatenation of top-K retrieved FAQ answers (no deps needed).
Input  : test_inputs.json  -- plain string array OR [{id, input:{question}}]
Output : results.json      -- [{id, output:{answer, sources}}]
"""
import json, os, re, sys
from pathlib import Path

MODEL      = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
MAX_TOKENS = 512
TOP_K      = int(os.getenv("TOP_K", "3"))

STOPWORDS = {
    "a","an","the","is","are","was","were","can","i","do","how","what",
    "will","my","we","why","who","where","and","or","for","to","in","of",
    "be","it","this","that","if","not","so","by","on","at","as","but",
    "with","from","have","has","their","they","you","your","me","us","our",
    "does","would","should","could","which","when","its","also","any","all",
}

SUFFIXES = ("ing", "tion", "tions", "ed", "er", "ers", "s", "es")

def stem(word):
    for suf in SUFFIXES:
        if len(word) > len(suf) + 3 and word.endswith(suf):
            return word[:-len(suf)]
    return word

def tokenize(text):
    return [stem(t) for t in re.findall(r"[a-z]+", text.lower())]

def build_index(faq):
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

def retrieve(query, index, k=TOP_K):
    q_tokens = [t for t in tokenize(query) if t not in STOPWORDS]
    q_set = set(q_tokens)
    if not q_set:
        return index[:k]
    scores = []
    for entry in index:
        overlap = sum(1 for t in q_set if t in entry["_tokens"])
        cat_hit = sum(2 for t in q_set if t in entry["_cat_tokens"])
        scores.append((overlap + cat_hit, entry))
    scores.sort(key=lambda x: -x[0])
    return [e for s, e in scores[:k] if s > 0] or [index[0]]

SYSTEM_PROMPT = (
    "You are a helpful Helios product support assistant. "
    "Answer the user's question using ONLY the FAQ excerpts provided. "
    "Be concise and accurate. If the excerpts do not contain enough information, "
    "say so rather than guessing."
)

def build_user_prompt(question, hits):
    excerpts = "\n\n".join(
        "[{} | {}]\nQ: {}\nA: {}".format(h["id"], h["category"], h["question"], h["answer"])
        for h in hits
    )
    return "FAQ excerpts:\n{}\n\nUser question: {}".format(excerpts, question)

def call_claude(question, hits):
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

def synthesize_fallback(hits):
    seen, parts = set(), []
    for h in hits:
        ans = h["answer"].strip()
        if ans not in seen:
            seen.add(ans)
            parts.append(ans)
    return " ".join(parts)

def load_inputs(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list) and raw and isinstance(raw[0], str):
        return [{"id": str(i + 1), "question": q} for i, q in enumerate(raw)]
    items = []
    for item in raw:
        q = item.get("input", {})
        if isinstance(q, dict):
            question = q.get("question") or q.get("query") or q.get("text") or ""
        else:
            question = str(q)
        items.append({"id": str(item.get("id", len(items) + 1)), "question": question})
    return items

def find_file(primary, fallbacks):
    for p in [primary] + fallbacks:
        if Path(p).exists():
            return Path(p)
    return Path(primary)

def main():
    input_file = find_file(
        os.getenv("INPUT_FILE", "test_inputs.json"),
        ["/app/test_inputs.json", "/data/test_inputs.json"]
    )
    output_file = Path(os.getenv("OUTPUT_FILE", "results.json"))
    dataset_file = find_file(
        os.getenv("DATASET_FILE", "dataset.json"),
        ["/app/dataset.json", "/data/dataset.json"]
    )

    print("input_file  : {} (exists={})".format(input_file, input_file.exists()))
    print("dataset_file: {} (exists={})".format(dataset_file, dataset_file.exists()))
    print("output_file : {}".format(output_file))

    try:
        with open(dataset_file, encoding="utf-8") as f:
            faq = json.load(f)
        index = build_index(faq)
    except Exception as exc:
        print("FATAL: cannot load dataset: {}".format(exc), file=sys.stderr)
        with open(output_file, "w") as f:
            json.dump([], f)
        return

    try:
        inputs = load_inputs(input_file)
    except Exception as exc:
        print("FATAL: cannot load inputs: {}".format(exc), file=sys.stderr)
        with open(output_file, "w") as f:
            json.dump([], f)
        return

    api = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print("RAG Agent  api={}  faq={}".format("yes" if api else "no (fallback)", len(faq)))
    print("Processing {} questions".format(len(inputs)))

    results = []
    for item in inputs:
        qid = item["id"]
        question = item["question"]
        try:
            hits = retrieve(question, index, TOP_K)
        except Exception:
            hits = index[:TOP_K]

        print("  [{}] {}".format(qid, question[:70]), end=" ", flush=True)

        answer = None
        if api:
            try:
                answer = call_claude(question, hits)
                print("API OK")
            except Exception as exc:
                print("API FAIL -> fallback")

        if answer is None:
            answer = synthesize_fallback(hits)
            if not api:
                print("FALLBACK")

        results.append({
            "id": qid,
            "output": {"answer": answer, "sources": [h["id"] for h in hits]},
        })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Done. {} answers -> {}".format(len(results), output_file))

if __name__ == "__main__":
    main()
