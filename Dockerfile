FROM python:3.11-slim

WORKDIR /app

# Agent + bundled FAQ dataset
COPY rag_agent.py .
COPY dataset.json .

# Evaluator mounts test_inputs.json at /app/test_inputs.json
# Agent writes results to /app/results.json
ENV INPUT_FILE=test_inputs.json
ENV OUTPUT_FILE=results.json
ENV DATASET_FILE=dataset.json

# Supply ANTHROPIC_API_KEY at runtime for live LLM mode:
#   docker run -e ANTHROPIC_API_KEY=sk-... -v $(pwd)/test_inputs.json:/app/test_inputs.json rag-agent
# Without a key the agent uses deterministic keyword-retrieval fallback (no external deps).
CMD ["python", "rag_agent.py"]
