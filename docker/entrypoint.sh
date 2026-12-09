#!/bin/sh
# Démarrage du conteneur : indexation (seuls les nouveaux passages sont vectorisés), puis interface.
set -e

# INGEST_WEB=1 indexe aussi les ~80 articles de data/sources_web.txt (20 à 30 min sur CPU la première fois).
if [ "${INGEST_WEB:-0}" = "1" ]; then
  python -m docagent.ingest
else
  python -m docagent.ingest --no-web
fi

exec streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true \
  --browser.gatherUsageStats false
