# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile
# ─────────────────────────────────────────────────────────────────────────────
#
# A Dockerfile is a RECIPE for building a "container" — a self-contained box
# that includes your code + all dependencies + Python itself.
#
# Why do we need it?
#   - So anyone can run your environment with ONE command: docker run ...
#   - Hugging Face Spaces requires a Dockerfile to deploy
#   - Ensures your code works exactly the same everywhere
#
# BUILD:  docker build -t email-triage-env .
# RUN:    docker run -p 7860:7860 email-triage-env
# ─────────────────────────────────────────────────────────────────────────────

# ── Base image ────────────────────────────────────────────────────────────────
# We start FROM an official Python image. "slim" means it's smaller/faster.
# python:3.11-slim gives us Python 3.11 with minimal OS packages.
FROM python:3.11-slim

# ── Working directory ─────────────────────────────────────────────────────────
# All commands below will run FROM this folder inside the container.
# Think of it like: "cd /app" at the start of the container.
WORKDIR /app

# ── System dependencies ───────────────────────────────────────────────────────
# Install OS-level packages we need. 
# --no-install-recommends keeps the image small.
# rm -rf /var/lib/apt/lists/* cleans up cache to reduce image size.
RUN apt-get update && apt-get install -y \
    curl \
    --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ───────────────────────────────────────────────────────
# COPY the requirements file FIRST (before copying your code).
# Why? Docker caches each step. If requirements don't change,
# it won't reinstall them every time — making rebuilds MUCH faster.
COPY server/requirements.txt .

# Install all Python packages listed in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────────────────
# Now copy your actual code into the container.
# "." means "everything in the current directory on your machine"
# "/app" means "put it here inside the container"
COPY server/ ./server/
COPY openenv.yaml .
COPY README.md .

# ── Hugging Face Spaces port ──────────────────────────────────────────────────
# HF Spaces requires port 7860. EXPOSE tells Docker which port to open.
# This doesn't "open" the port itself — it's documentation for Docker.
EXPOSE 7860

# ── Environment variables ─────────────────────────────────────────────────────
# PORT=7860 tells uvicorn which port to listen on.
# PYTHONPATH=/app makes Python find our modules correctly.
ENV PORT=7860
ENV PYTHONPATH=/app

# ── Start command ─────────────────────────────────────────────────────────────
# This runs when the container starts.
# uvicorn is a fast Python web server.
#   server.app:app  — find the 'app' object in server/app.py
#   --host 0.0.0.0  — listen on ALL network interfaces (required for Docker)
#   --port 7860     — listen on port 7860
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]