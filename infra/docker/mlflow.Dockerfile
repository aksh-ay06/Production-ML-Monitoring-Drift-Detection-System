# MLflow Tracking Server (pinned to match your host)
FROM python:3.12-slim

# minimal deps (curl optional, psycopg2-binary avoids needing libpq-dev)
RUN apt-get update && apt-get install -y --no-install-recommends curl \
  && rm -rf /var/lib/apt/lists/*

# Keep in step with the mlflow client the API/pipelines install. 3.8.1 imports
# a SQLAlchemy pool class that SQLAlchemy 2.1 removed, so it cannot start
# against a fresh pip resolve.
RUN pip install --no-cache-dir mlflow==3.18.0 psycopg2-binary

RUN mkdir -p /mlflow/artifacts
EXPOSE 5000

# Note: artifacts + backend are configured via docker-compose command
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
