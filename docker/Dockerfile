FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=4 \
    PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=15

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work

# Heavy wheel first, in its own layer, so a later failure does not redo it.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.2.2+cpu

COPY requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt

# DGL 2.1.0 ships its graphbolt library only for torch <= 2.2.1 (and torchdata 0.7.1 pins 2.2.1).
# Added as a last layer to reuse the cached layers above; fold into requirements.txt on a clean rebuild.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.2.1+cpu

COPY requirements-extra.txt /tmp/requirements-extra.txt
RUN pip install -r /tmp/requirements-extra.txt

CMD ["bash"]
