# Reproducible Container Environment for ProActTrace (IEEE/ACM Artifact Evaluation)
FROM python:3.12-slim

LABEL org.opencontainers.image.title="ProActTrace"
LABEL org.opencontainers.image.description="Privacy-Preserving, Counterfactual-Branching Benchmark for Proactive Multi-Agent LLM Systems"
LABEL org.opencontainers.image.source="https://github.com/xifezhao/ProActTrace"

WORKDIR /workspace/ProActTrace

COPY pyproject.toml README.md LICENSE CITATION.cff DATASHEET.md ARTIFACT_EVALUATION.md Makefile ./
COPY configs/ ./configs/
COPY features/ ./features/
COPY src/ ./src/
COPY experiments/ ./experiments/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

ENV PYTHONPATH="/workspace/ProActTrace/src:/workspace/ProActTrace"
ENV PYTHONUNBUFFERED=1

RUN python3 -m unittest discover -s tests -v

CMD ["python3", "scripts/reproduce_all.py", "--mode", "full"]
