# Free Hugging Face Space (CPU basic, 16 GB RAM) that runs our model API: app/server.py
FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
# CPU-only PyTorch: much smaller than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
USER user
ENV HOST=0.0.0.0 PORT=7860 HF_HOME=/tmp/hf_cache
EXPOSE 7860
CMD ["python", "app/server.py"]
