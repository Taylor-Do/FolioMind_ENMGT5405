# FolioMind: Streamlit dashboard + LangGraph agents, Python 3.11.
#   docker build -t foliomind .
#   docker run --rm -p 8501:8501 foliomind              -> http://localhost:8501
#   docker run --rm foliomind pytest                    -> run the test suite
#   docker run --rm foliomind python -m eval.baselines  -> evaluation baselines
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Offline replay by default: runs with no API keys or network. Override at `docker run -e`.
    FOLIOMIND_OFFLINE=1 \
    FOLIOMIND_PLACEHOLDER=0 \
    FOLIOMIND_CACHE_DIR=/app/data/cache \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Tectonic (LaTeX engine) so the dashboard can offer the PDF reports, not just the .tex.
# Static build for the image's architecture (amd64 or arm64, e.g. Apple Silicon).
ARG TECTONIC_VERSION=0.17.0
ARG TARGETARCH
RUN case "${TARGETARCH:-amd64}" in \
        amd64) triple=x86_64-unknown-linux-musl ;; \
        arm64) triple=aarch64-unknown-linux-musl ;; \
        *) echo "unsupported architecture: $TARGETARCH" && exit 1 ;; \
    esac \
    && python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], '/tmp/tectonic.tar.gz')" \
        "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40${TECTONIC_VERSION}/tectonic-${TECTONIC_VERSION}-${triple}.tar.gz" \
    && tar -xzf /tmp/tectonic.tar.gz -C /usr/local/bin tectonic \
    && rm /tmp/tectonic.tar.gz \
    && tectonic --version

# Dependencies first so code edits don't invalidate the pip layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Run as a non-root user; the cache directory must stay writable.
RUN useradd --create-home --uid 1000 folio \
    && mkdir -p /app/data/cache \
    && chown -R folio:folio /app
USER folio

# Compile both reports once at build time so Tectonic's LaTeX packages are cached in the image
# and PDFs work at run time without network access.
RUN python -m pytest -q -p no:cacheprovider tests/test_latex.py

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
