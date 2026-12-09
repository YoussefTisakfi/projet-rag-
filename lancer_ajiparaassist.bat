@echo off
chcp 65001 >nul
title AjiparaAssist - Agent de recherche documentaire
cd /d "%~dp0"
echo [0/4] Arret d une ancienne instance (ports 8501 a 8503)...
for %%P in (8501 8502 8503) do for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":%%P " ^| findstr "LISTENING"') do taskkill /PID %%p /F >nul 2>&1
echo [1/4] Environnement Python...
call .venv\Scripts\activate.bat
echo [2/4] Dependances...
python -m pip install -q rank-bm25
echo [3/4] Indexation : documents de data\ajipara + liens de data\sources_web.txt
echo       (seuls les nouveaux passages sont vectorises ; 70 nouveaux articles : compter 20 a 30 min sur CPU, une seule fois)
python -m docagent.ingest
echo [4/4] Lancement de l interface : http://localhost:8501
streamlit run app.py
pause
