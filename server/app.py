"""
FASTAPI SERVER — server/app.py
===============================
This file turns our EmailTriageEnvironment into a REAL WEB SERVER
that can be called over the internet.

OpenEnv's `create_app()` does all the heavy lifting — it automatically creates:
  - GET  /health     → check if server is alive
  - POST /reset      → start a new episode  
  - POST /step       → take an action
  - GET  /state      → see current state
  - GET  /schema     → see action/observation types
  - GET  /metadata   → environment info
  - GET  /web        → a nice Gradio UI you can use in the browser!
  - WS   /ws         → WebSocket connection (used by inference script)

All you need to do is pass in:
  1. Your environment class (or factory function)
  2. Your Action class
  3. Your Observation class
"""

from openenv.core.env_server.http_server import create_app

from .environment import EmailTriageEnvironment, EmailAction, EmailObservation

# create_app() wraps everything into a FastAPI application.
# env=EmailTriageEnvironment  — pass the CLASS (not an instance!), 
#     OpenEnv creates fresh instances per session automatically.
# action_cls=EmailAction       — so OpenEnv knows how to parse incoming actions
# observation_cls=EmailObservation — so OpenEnv knows how to format outgoing observations
# env_name="email-triage-env"  — used to load README.md for the web UI

app = create_app(
    env=EmailTriageEnvironment,
    action_cls=EmailAction,
    observation_cls=EmailObservation,
    env_name="email-triage-env",
)

# That's it! The entire HTTP API is now configured.
# To run locally:  uvicorn server.app:app --reload --port 7860