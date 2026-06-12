FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip

RUN pip install \
    --default-timeout=300 \
    --retries=20 \
    --no-cache-dir \
    -r requirements.txt

COPY . .

CMD ["python", "main.py"]