# Multi-stage container image for ChitraKala (Streamlit backup deployment)
FROM python:3.15-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project


FROM python:3.15-slim AS runtime

RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --create-home --home-dir /home/appuser appuser

WORKDIR /app

ENV PATH="/app/.venv/bin:${PATH}" \
    HOME="/home/appuser" \
    MPLCONFIGDIR="/home/appuser/.config/matplotlib" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT="8501" \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS="false"

COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --chown=appuser:appgroup .streamlit ./.streamlit
COPY --chown=appuser:appgroup math_core ./math_core
COPY --chown=appuser:appgroup ui ./ui
COPY --chown=appuser:appgroup streamlit_app.py verify_math.py ./

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8501'); urllib.request.urlopen(f'http://127.0.0.1:{p}/_stcore/health', timeout=4)"

# Override local loopback bind (127.0.0.1 in config.toml) for container networking.
CMD ["sh", "-c", "exec streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true"]
