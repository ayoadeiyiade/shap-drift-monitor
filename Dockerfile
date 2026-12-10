FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY shapdrift ./shapdrift
RUN pip install --no-cache-dir ".[service]"

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "shapdrift-demo serve --port ${PORT}"]
