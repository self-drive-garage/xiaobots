FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /usr/local/bin/uv
WORKDIR /opt/Automodel
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:${PATH}" UV_NO_CACHE=1
# Use the project's standard PyTorch CUDA 13 lock and PyTorch-native optimizer.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git ca-certificates libnuma1 libgomp1 libsndfile1 && \
    curl -fsSL --retry 3 https://codeload.github.com/NVIDIA-NeMo/Automodel/tar.gz/5dafb6a4717bb914b144ed457d7b9a10bdefb1b8 -o /tmp/automodel.tar.gz && \
    echo "c3c408d757ee9536502f23790b7c2e92c166a3b495a648567814b407cad0d473  /tmp/automodel.tar.gz" | sha256sum -c - && \
    tar -xzf /tmp/automodel.tar.gz --strip-components=1 && \
    uv sync --frozen --no-default-groups --extra fla --extra vlm --extra vlm-media && \
    python -c 'import torch, cv2, torchao; from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM; from nemo_automodel.components.models.nemochonk.processing import NemoChonkProcessor'
