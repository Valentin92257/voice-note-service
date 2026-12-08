FROM voice-capacity-bot:latest

USER root
RUN python -m pip install --no-cache-dir 'torch==2.11.0+cpu' 'torchaudio==2.11.0+cpu' \
        --index-url https://download.pytorch.org/whl/cpu
COPY . /opt/gigaam
RUN python -m pip install --no-cache-dir /opt/gigaam
USER 10001:10001
