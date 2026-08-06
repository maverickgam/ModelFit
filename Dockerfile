FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY backend backend
COPY sync sync
COPY config config
COPY data data
RUN pip install --no-cache-dir .
ENV MODELFIT_DATABASE_URL=sqlite:////data/modelfit.db
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

