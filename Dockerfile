FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY application ./application

ENV PORT=5000

CMD ["sh", "-c", "gunicorn -b 0.0.0.0:${PORT} application:app"]
