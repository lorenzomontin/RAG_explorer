# Start from a small image that already has Python
FROM python:3.13-slim
WORKDIR /app

# CPU-only PyTorch: much smaller than the default GPU build
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# Dependencies first, so Docker can reuse this step when only code changes
COPY pyproject.toml README.md ./
RUN mkdir -p src/rag && pip install --no-cache-dir .

# Then the code
COPY src ./src
COPY app.py ./
ENV PYTHONPATH=/app/src
# Listen outside the container, not only on its own localhost
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "app.py"]
