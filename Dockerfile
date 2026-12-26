FROM python:3.11-slim

WORKDIR /app
ENV HF_HOME=/app/.cache/huggingface

COPY requirements.txt .
# CPU build of torch first: the default Linux build adds gigabytes of GPU libraries
RUN pip install --no-cache-dir "$(grep '^torch==' requirements.txt)" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
