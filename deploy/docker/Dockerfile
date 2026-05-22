FROM python:3.11-slim

WORKDIR /app

# Install torch CPU-only first (needs special index URL)
RUN pip install --no-cache-dir torch==2.1.2 \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY assistants/ assistants/
COPY observability/ observability/
COPY .env.example .env

ENV PYTHONPATH=/app
ENV PYTHONIOENCODING=utf-8
ENV KMP_DUPLICATE_LIB_OK=TRUE

# Pre-download model at build time so container starts instantly
RUN python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; \
    AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct'); \
    AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')"

CMD ["python", "assistants/oss/main.py"]
