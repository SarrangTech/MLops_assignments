# Serving image for the Lab 5 FastAPI app.
# Build (from this folder, after running python -m src.train):
#   docker build -t lab5-serving .
# Run:
#   docker run -p 8000:8000 lab5-serving
# Then open http://127.0.0.1:8000/docs
FROM python:3.12-slim
WORKDIR /srv/lab5
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY app ./app
COPY artifacts ./artifacts
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
