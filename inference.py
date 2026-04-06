"""
inference.py  ←  MUST be in root directory, MUST be named exactly this
═══════════════════════════════════════════════════════════════════════
This script is the "examiner" — it:
  1. Starts the environment
  2. Connects an AI (via OpenAI API) to it
  3. Runs the AI through all 3 tasks
  4. Scores the AI's performance
  5. Prints structured logs in the EXACT format the hackathon requires

WHY MUST IT FOLLOW THE LOG FORMAT?
  The hackathon auto-scores your submission by parsing these logs.
  Any deviation in field names or format = wrong score.

REQUIRED ENVIRONMENT VARIABLES:
  API_BASE_URL  — The LLM API endpoint (e.g. https://api.openai.com/v1)
  MODEL_NAME    — The model to use (e.g. gpt-4o-mini)
  HF_TOKEN      — Your Hugging Face token (for private spaces)
"""

import asyncio
import json
import os
import sys
import time

from openai import AsyncOpenAI
from openenv.core.generic_client import GenericEnvClient

# ─────────────────────────────────────────────
# CONFIGURATION — read from environment variables
# The hackathon requires these exact variable names
# ─────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.groq.com/openai/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME", "llama-3.3-70b-versatile")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")  # paste gsk_... key

# The URL of your deployed Hugging Face Space
# When running locally, use http://localhost:7860
ENV_URL = os.environ.get("ENV_URL","https://DineshKasi-email-triage-env.hf.space")

# Task IDs to run. The hackathon requires at least 3 tasks.
TASKS = [1, 2, 3]

# Max steps per task (safety limit to prevent infinite loops)
MAX_STEPS_PER_TASK = 10

# Score threshold to consider a task "successful"
SUCCESS_SCORE_THRESHOLD = 0.6


# ─────────────────────────────────────────────
# REQUIRED LOG FUNCTIONS
# These print in the EXACT format the hackathon expects.
# DO NOT change the field names or format.
# ─────────────────────────────────────────────

def log_start(task_id: int):
    """Print [START] log — called once at the beginning of each task."""
    print(json.dumps({
        "type": "START",
        "task_id": task_id,
        "timestamp": time.time(),
    }), flush=True)


def log_step(step: int, action: dict, reward: float, done: bool, error=None):
    """Print [STEP] log — called after each step."""
    print(json.dumps({
        "type": "STEP",
        "step": step,
        "action": action,
        "reward": reward,
        "done": done,
        "error": str(error) if error else None,
    }), flush=True)


def log_end(success: bool, steps: int, score: float, rewards: list):
    """Print [END] log — called at the end of each task."""
    print(json.dumps({
        "type": "END",
        "success": success,
        "steps": steps,
        "score": score,
        "rewards": rewards,
    }), flush=True)


# ─────────────────────────────────────────────
# AI AGENT: Build the prompt and call the LLM
# ─────────────────────────────────────────────

def build_prompt(observation: dict, task_id: int) -> str:
    """
    Convert the environment observation into a prompt for the LLM.
    
    We tell the LLM:
    - What the task is
    - What email it's looking at
    - What format to respond in (JSON)
    """
    email_subject  = observation.get("email_subject", "")
    email_body     = observation.get("email_body", "")
    email_sender   = observation.get("email_sender", "")
    task_desc      = observation.get("task_description", "")
    feedback       = observation.get("feedback", "")

    prompt = f"""You are an email triage assistant. Your job is to classify emails.

TASK: {task_desc}

CURRENT EMAIL:
  From:    {email_sender}
  Subject: {email_subject}
  Body:    {email_body}

PREVIOUS FEEDBACK: {feedback}

INSTRUCTIONS:
Classify this email and respond with ONLY valid JSON in this exact format:
{{
  "label": "<spam|normal|urgent>",
  "priority": "<high|medium|low>",
  "response": "<short 1-2 sentence reply, or empty string for spam>"
}}

Rules:
- label must be exactly one of: spam, normal, urgent
- priority must be exactly one of: high, medium, low  
- For spam emails, set response to ""
- For urgent/normal emails in Task 3, write a brief professional reply
- Respond with ONLY the JSON, no explanation
"""
    return prompt


async def get_llm_action(client: AsyncOpenAI, observation: dict, task_id: int) -> dict:
    """
    Call the LLM and parse its response into an action dict.
    Returns a dict with: label, priority, response
    """
    prompt = build_prompt(observation, task_id)
    
    try:
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert email triage assistant. Always respond with valid JSON only."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,   # Low temperature = more deterministic/consistent
            max_tokens=200,
        )
        
        # Parse the JSON response
        content = response.choices[0].message.content.strip()
        
        # Remove markdown code blocks if present (some models add ```json ... ```)
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        
        action = json.loads(content)
        return action
        
    except Exception as e:
        # If anything fails, return a safe default action
        print(f"[DEBUG] LLM call failed: {e}", flush=True)
        return {"label": "normal", "priority": "medium", "response": ""}


# ─────────────────────────────────────────────
# MAIN LOOP: Run one task
# ─────────────────────────────────────────────

async def run_task(env_url: str, task_id: int, llm_client: AsyncOpenAI):
    """
    Run the AI through one complete task.
    
    Flow:
    1. Connect to environment
    2. Reset with task_id
    3. Loop: get observation → ask LLM → send action → get reward
    4. Log everything in required format
    5. Return final score
    """
    log_start(task_id)
    
    rewards = []
    steps_taken = 0
    success = False
    score = 0.0

    # Connect to environment using WebSocket (GenericEnvClient)
    # base_url is the HTTP URL of your HF Space or local server
    env = GenericEnvClient(base_url=env_url)
    
    try:
        await env.connect()
        
        # Reset the environment with our chosen task
        result = await env.reset(task_id=task_id)
        obs = result.observation  # This is a dict when using GenericEnvClient
        
        # Main episode loop
        for step in range(1, MAX_STEPS_PER_TASK + 1):
            
            # If environment already says done, stop
            if result.done:
                break
            
            # Ask the LLM what action to take
            action_dict = await get_llm_action(llm_client, obs, task_id)
            
            # Take the action in the environment
            result = await env.step(action_dict)
            obs = result.observation
            
            reward = result.reward or 0.0
            done = result.done
            
            rewards.append(reward)
            steps_taken = step
            
            # Log this step (REQUIRED format)
            log_step(step=step, action=action_dict, reward=reward, done=done, error=None)
            
            if done:
                break
        
        # Calculate final score (average reward across all steps)
        score = sum(rewards) / len(rewards) if rewards else 0.0
        score = min(max(score, 0.0), 1.0)  # Clamp to [0, 1]
        success = score >= SUCCESS_SCORE_THRESHOLD
        
    except Exception as e:
        log_step(step=steps_taken, action={}, reward=0.0, done=True, error=e)
    finally:
        await env.close()
        # Log the end of this task (REQUIRED format)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
    
    return score


# ─────────────────────────────────────────────
# ENTRY POINT: Run all 3 tasks
# ─────────────────────────────────────────────

async def main():
    """
    Main entry point. Runs all 3 tasks and prints summary.
    """
    print(f"[INFO] Starting Email Triage inference", flush=True)
    print(f"[INFO] Model: {MODEL_NAME}", flush=True)
    print(f"[INFO] API:   {API_BASE_URL}", flush=True)
    print(f"[INFO] Env:   {ENV_URL}", flush=True)

    # Create the OpenAI client (works with any OpenAI-compatible API)
    llm_client = AsyncOpenAI(
        api_key=HF_TOKEN or "not-needed",
        base_url=API_BASE_URL,
    )

    # Run all tasks and collect scores
    all_scores = []
    for task_id in TASKS:
        print(f"\n{'='*50}", flush=True)
        print(f"[INFO] Running Task {task_id}", flush=True)
        print(f"{'='*50}", flush=True)
        
        score = await run_task(
            env_url=ENV_URL,
            task_id=task_id,
            llm_client=llm_client,
        )
        all_scores.append(score)
        print(f"[INFO] Task {task_id} Score: {score:.3f}", flush=True)

    # Final summary
    overall = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"\n{'='*50}", flush=True)
    print(f"[SUMMARY] Task scores: {[f'{s:.3f}' for s in all_scores]}", flush=True)
    print(f"[SUMMARY] Overall score: {overall:.3f}", flush=True)
    print(f"{'='*50}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())