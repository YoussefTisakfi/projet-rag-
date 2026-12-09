# Image de l'application AjiparaAssist (interface Streamlit + pipeline RAG).
# Le LLM tourne dans le service « ollama » de docker-compose.yml : voir ce fichier pour le lancement en une commande.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/huggingface

WORKDIR /app

# 1. torch en version CPU (pas de GPU requis), même version que requirements.lock.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0

# 2. Dépendances figées (couche mise en cache tant que le fichier ne change pas)
COPY requirements.lock.txt ./
RUN pip install -r requirements.lock.txt

# 3. Code et données du corpus
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .
COPY app.py ./
COPY .streamlit ./.streamlit
COPY assets ./assets
COPY data/ajipara ./data/ajipara
COPY data/questions.json data/sources_web.txt ./data/
COPY models ./models
COPY docker/entrypoint.sh ./docker/entrypoint.sh

# Utilisateur non root (garde-fou : l'application n'a pas besoin des droits administrateur)
RUN useradd --create-home appuser \
    && mkdir -p /app/data/chroma /app/data/logs /app/data/summaries /models/huggingface \
    && chown -R appuser:appuser /app/data /models
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

ENTRYPOINT ["sh", "/app/docker/entrypoint.sh"]
