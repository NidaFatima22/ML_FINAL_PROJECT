# Hugging Face Docker Space for the Term Deposit Subscription Predictor.
#
# Build:  docker build -t term-deposit-predictor .
# Run:    docker run --rm -p 7860:7860 term-deposit-predictor
# Then open http://127.0.0.1:7860
FROM python:3.12-slim

# Spaces run the container as uid 1000; writing anywhere else is refused.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    HOME=/home/user \
    MPLCONFIGDIR=/tmp/matplotlib

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Dependencies first, so a code change does not re-resolve the wheel set.
COPY --chown=user:user requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Only what the server actually needs at run time.
COPY --chown=user:user server.py model_utils.py ./
COPY --chown=user:user artifacts/ ./artifacts/
COPY --chown=user:user frontend/ ./frontend/
COPY --chown=user:user app/features_runtime.py app/id3_runtime.py ./app/
# Only the one table /api/results reads. The rest of results/ is ~17 MB of
# figures and prepared CSVs that the server never opens.
COPY --chown=user:user results/final/final_results_all_scenarios.csv ./results/final/

USER user
EXPOSE 7860

# Fail the build rather than the Space if the bundle will not unpickle here.
RUN python -c "import joblib, model_utils; b = joblib.load('artifacts/bundle.joblib'); \
print('bundle OK:', list(b['models']))"

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; \
urllib.request.urlopen('http://127.0.0.1:7860/api/health').read()" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
