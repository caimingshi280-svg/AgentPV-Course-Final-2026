# Cloud agent service (Component 4 / 6).
# Stack: FastAPI + RAG (TF-IDF on sklearn) + Mock LLM (MVP).
# Dense retrieval is optional and installed when requested at build time.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

ARG INSTALL_DENSE_RAG=0
COPY requirements ./requirements
RUN pip install -r requirements/http-runtime.txt numpy==2.3.5 scikit-learn==1.8.0 Jinja2==3.1.6 \
 && if [ "$INSTALL_DENSE_RAG" = "1" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.11.0+cpu \
      && pip install 'torch==2.11.0' chromadb==0.5.23 sentence-transformers==3.4.1; \
    fi \
 && pip check

COPY api ./api
COPY agent ./agent
COPY configs ./configs
COPY rag ./rag
COPY tools ./tools
COPY utils ./utils

EXPOSE 8001

CMD ["uvicorn", "api.agent_service:app", "--host", "0.0.0.0", "--port", "8001"]
