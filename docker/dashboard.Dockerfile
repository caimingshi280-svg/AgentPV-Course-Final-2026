# Streamlit operator dashboard (Component 6).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install pinned deps (rule §23). Dashboard needs:
#   - dashboard.txt   (streamlit + altair + pyarrow)
COPY requirements ./requirements
RUN pip install -r requirements/dashboard.txt \
 && pip check

COPY api ./api
COPY configs ./configs
COPY dashboard ./dashboard
COPY orchestrator ./orchestrator
COPY simulation ./simulation
COPY utils ./utils

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
