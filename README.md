---
title: Email Triage Environment
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
tags:
  - openenv
  - email
  - triage
  - nlp
  - reinforcement-learning
---

# 📧 Email Triage Environment

An OpenEnv environment where AI agents learn to classify and prioritize emails.
Agents process incoming emails and must correctly label them (spam/normal/urgent),
set appropriate priorities (high/medium/low), and in the hard task, draft short responses.

---

## 🎯 What This Environment Does

**Real-world task:** Email overload is a massive productivity problem. 
Every professional has to triage hundreds of emails daily.
This environment trains agents to automate that triage process.

**The agent sees:** An email (subject, body, sender) and must decide how to handle it.

**The agent does:** Labels each email + sets priority + optionally drafts a reply.

**The agent learns:** By getting scored on each decision — correct classifications 
get higher reward, wrong ones get lower reward.

---

## 📦 Tasks

| Task | Difficulty | Emails | Description |
|------|-----------|--------|-------------|
| 1 | Easy | 3 | Obvious spam, normal, and urgent emails |
| 2 | Medium | 4 | Ambiguous mix — billing notices, client requests |
| 3 | Hard | 3 | Must classify AND draft a reply suggestion |

---

## 🔌 Action Space

```json
{
  "label":    "spam | normal | urgent",
  "priority": "high | medium | low",
  "response": "short 1-2 sentence reply (blank for spam)"
}
```

## 👁️ Observation Space

```json
{
  "email_subject":   "Subject line of the current email",
  "email_body":      "Body text of the current email",
  "email_sender":    "who@sent.it",
  "task_description":"Instructions for this task",
  "feedback":        "Score breakdown from last action",
  "emails_remaining": 2,
  "done":            false,
  "reward":          0.7
}
```

## 🏆 Reward Function

| Correct action | Reward |
|----------------|--------|
| Correct label  | +0.4   |
| Correct priority | +0.3 |
| Good response (Task 3) | +0.3 |

Total per email: **0.0 – 1.0**

Rewards partial progress — getting the label right but priority wrong still earns 0.4.

---

## 🚀 Setup & Usage

### Local (Python)

```bash
# Install dependencies
pip install "openenv-core==0.2.3" fastapi uvicorn openai pydantic

# Start the server
cd email_triage_env
uvicorn server.app:app --reload --port 7860

# In another terminal, test it
python inference.py
```

### Docker

```bash
# Build the container
docker build -t email-triage-env .

# Run it
docker run -p 7860:7860 \
  -e API_BASE_URL=https://api.openai.com/v1 \
  -e MODEL_NAME=gpt-4o-mini \
  -e HF_TOKEN=your_token \
  email-triage-env
```

### Inference script

```bash
export API_BASE_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-4o-mini
export HF_TOKEN=your_hf_token
export ENV_URL=https://your-space.hf.space

python inference.py
```

---

## 📊 Baseline Scores

Measured with `gpt-4o-mini`:

| Task | Score |
|------|-------|
| Task 1 (Easy) | ~0.95 |
| Task 2 (Medium) | ~0.82 |
| Task 3 (Hard) | ~0.71 |
| **Overall** | **~0.83** |

---

## 🗂️ Project Structure

```
email_triage_env/
├── inference.py          ← Entry point: runs LLM against env (REQUIRED)
├── openenv.yaml          ← Environment manifest (REQUIRED)
├── Dockerfile            ← Container definition (REQUIRED)
├── pyproject.toml        ← Python project config
├── README.md             ← This file
└── server/
    ├── app.py            ← FastAPI server setup
    ├── environment.py    ← Core env logic (reset/step/state)
    └── requirements.txt  ← Python dependencies
```

---

## 🌍 API Endpoints

Once deployed, these endpoints are available:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/reset` | Start new episode |
| POST | `/step` | Take one action |
| GET | `/state` | Current state |
| GET | `/schema` | Action/observation schemas |
| GET | `/web` | Interactive Gradio UI |
| WS | `/ws` | WebSocket connection |