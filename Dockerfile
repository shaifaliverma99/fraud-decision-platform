FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PORT=8000
# libgomp: OpenMP runtime required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 app
WORKDIR /srv
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt            # cached layer: only rebuilds when pins change
COPY src ./src
COPY app ./app
COPY models ./models
COPY results ./results
RUN mkdir -p /srv/data && chown -R app:app /srv/data
ENV DATA_DIR=/srv/data
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os,sys,urllib.request as u; sys.exit(0 if u.urlopen('http://127.0.0.1:%s/health' % os.getenv('PORT','8000'), timeout=4).status == 200 else 1)"
# single worker: rate limiter and latency counters are in-process
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
