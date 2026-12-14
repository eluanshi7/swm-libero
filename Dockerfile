FROM python:3.11-slim

WORKDIR /workspace
COPY pyproject.toml README.md LICENSE ./
COPY swm ./swm
COPY docs ./docs
RUN pip install --no-cache-dir .

COPY tests ./tests
CMD ["sh", "-c", "python -m swm.libero_leaderboard dry_run=1 && python -m unittest discover -s tests -q"]
