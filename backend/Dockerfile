# AI server for the online demo (Hugging Face Spaces, Docker SDK, free CPU tier).
# Runs in DEMO_MODE: uses demo/demo_bundle.npz (12 demo patients) instead of the 1 GB dataset.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
ENV HOME=/home/user PYTHONUNBUFFERED=1 DEMO_MODE=1 HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

USER user
COPY --chown=user config.py ./
COPY --chown=user pipeline ./pipeline
COPY --chown=user api ./api
COPY --chown=user models ./models
COPY --chown=user demo ./demo

# Download the pretrained weights at build time so the first visitor doesn't wait for them.
RUN python -c "from pipeline.features import ImageEncoder, TextEncoder; from pipeline.images import LungCropper; ImageEncoder(); TextEncoder(); LungCropper()"

EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
