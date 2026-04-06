"""
EMAIL TRIAGE ENVIRONMENT — server/environment.py
=================================================
This is the BRAIN of the project. It defines:
  1. What the AI agent SEES  (Observation)
  2. What the AI agent CAN DO (Action)
  3. What the current situation IS (State)
  4. The three TASKS it must complete
  5. How REWARDS are calculated

Think of this like: you're the teacher, the AI is the student.
You give the student emails to sort, grade their answers, and give scores.
"""

import random
import uuid
from typing import Optional

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


# ─────────────────────────────────────────────
# STEP 1: Define what the AI agent SEES
# ─────────────────────────────────────────────
# This is what the environment sends BACK to the agent after every action.
# Like a feedback letter: "Here's the email you're looking at, here's your score."

class EmailObservation(Observation):
    """
    What the AI sees at each step.
    
    Fields:
      - email_subject: The subject line of the current email
      - email_body:    The body text of the current email
      - email_sender:  Who sent it
      - task_description: What we're asking the AI to do
      - feedback:     Our feedback on the AI's last action (empty on first step)
      - emails_remaining: How many emails are left to process
    
    The base Observation class already gives us:
      - done:   bool   (is the episode over?)
      - reward: float  (score for this step, 0.0 to 1.0)
    """
    email_subject: str = ""
    email_body: str = ""
    email_sender: str = ""
    task_description: str = ""
    feedback: str = ""
    emails_remaining: int = 0


# ─────────────────────────────────────────────
# STEP 2: Define what the AI agent CAN DO
# ─────────────────────────────────────────────
# This is what the agent SENDS to us.
# Like a student filling in a form: "I think this email is URGENT from WORK"

class EmailAction(Action):
    """
    What the AI does each step.
    
    Fields:
      - label:    How to categorize this email (urgent/normal/spam)
      - priority: How important is it? (high/medium/low)
      - response: A short suggested response (for harder tasks)
    
    The base Action class already gives us:
      - metadata: dict  (optional extra info)
    """
    label: str = ""        # Options: "urgent", "normal", "spam"
    priority: str = ""     # Options: "high", "medium", "low"
    response: str = ""     # A short reply suggestion (used in hard task)


# ─────────────────────────────────────────────
# STEP 3: Define the current STATE of the environment
# ─────────────────────────────────────────────
# State is the internal bookkeeping — what WE track behind the scenes.
# The agent can see this with state() but it's mostly for our own logic.

class EmailState(State):
    """
    Internal state the environment tracks.
    
    The base State gives us:
      - episode_id:  str  (unique ID for this run)
      - step_count:  int  (how many steps have been taken)
    
    We add:
      - task_id:       which task (1=easy, 2=medium, 3=hard)
      - total_reward:  accumulated reward so far
      - emails_done:   how many emails processed
    """
    task_id: int = 1
    total_reward: float = 0.0
    emails_done: int = 0


# ─────────────────────────────────────────────
# STEP 4: Sample email data for each task
# ─────────────────────────────────────────────
# These are the "questions in the exam" — fake emails the AI must sort.

TASK_1_EMAILS = [
    # EASY task: Very obvious spam vs. non-spam
    {
        "subject": "WINNER! Claim your $1,000,000 prize NOW!!!",
        "body": "You have won our lottery. Click here to claim prize. Limited time!",
        "sender": "noreply@totally-legit-lottery.biz",
        "correct_label": "spam",
        "correct_priority": "low",
    },
    {
        "subject": "Team standup today at 3pm",
        "body": "Hi, just a reminder about our daily standup. Zoom link in calendar.",
        "sender": "manager@company.com",
        "correct_label": "normal",
        "correct_priority": "medium",
    },
    {
        "subject": "SERVER DOWN - production outage!!!",
        "body": "Our main server is not responding. Customers are affected. Need help NOW.",
        "sender": "alerts@company.com",
        "correct_label": "urgent",
        "correct_priority": "high",
    },
]

TASK_2_EMAILS = [
    # MEDIUM task: Mix of ambiguous emails
    {
        "subject": "Quick question about the project",
        "body": "Hey, when you get a chance could you look at the budget doc? No rush.",
        "sender": "colleague@company.com",
        "correct_label": "normal",
        "correct_priority": "low",
    },
    {
        "subject": "Invoice #4521 overdue - FINAL NOTICE",
        "body": "Your invoice of $5,000 was due 30 days ago. Please pay immediately or service will be suspended.",
        "sender": "billing@vendor.com",
        "correct_label": "urgent",
        "correct_priority": "high",
    },
    {
        "subject": "You may have won a gift card",
        "body": "As a valued customer complete our survey for a chance to win.",
        "sender": "survey@retail-chain.com",
        "correct_label": "spam",
        "correct_priority": "low",
    },
    {
        "subject": "Rescheduling our meeting",
        "body": "Can we move Thursday's call to Friday? Let me know what works for you.",
        "sender": "client@bigcorp.com",
        "correct_label": "normal",
        "correct_priority": "medium",
    },
]

TASK_3_EMAILS = [
    # HARD task: AI must ALSO suggest a response
    {
        "subject": "Urgent: Contract renewal deadline tomorrow",
        "body": "Our contract expires tomorrow at midnight. We need your signature ASAP or the deal is void. Please review attached terms.",
        "sender": "legal@partner.com",
        "correct_label": "urgent",
        "correct_priority": "high",
        "expected_response_keywords": ["review", "sign", "contract", "confirm"],
    },
    {
        "subject": "Employee satisfaction survey",
        "body": "Please take 10 minutes to fill out our annual satisfaction survey. Deadline is end of month.",
        "sender": "hr@company.com",
        "correct_label": "normal",
        "correct_priority": "low",
        "expected_response_keywords": ["complete", "survey", "thank", "submit"],
    },
    {
        "subject": "Free iPhone 15 - you've been selected!",
        "body": "Congratulations! You've been randomly selected to receive a free iPhone. Just pay $9.99 shipping.",
        "sender": "offers@free-stuff-4u.net",
        "correct_label": "spam",
        "correct_priority": "low",
        "expected_response_keywords": [],  # No response needed for spam
    },
]


# ─────────────────────────────────────────────
# STEP 5: The main Environment class
# ─────────────────────────────────────────────
# This is what OpenEnv actually runs. It must implement:
#   reset() — start fresh
#   step()  — process one action
#   state   — property that returns current state

class EmailTriageEnvironment(Environment):
    """
    Email Triage Environment
    
    An AI agent is given emails one at a time. For each email, the agent
    must classify it (spam/normal/urgent) and set a priority (high/medium/low).
    In the hard task, it must also suggest a short response.
    
    3 Tasks:
      Task 1 (Easy):   3 obvious emails, only label+priority needed
      Task 2 (Medium): 4 mixed emails, only label+priority needed  
      Task 3 (Hard):   3 emails, need label+priority+response suggestion
    
    Rewards:
      - Correct label:    +0.4
      - Correct priority: +0.3
      - Good response:    +0.3 (hard task only)
      - Wrong label:       0.0
      - Wrong priority:    0.0
    """

    def __init__(self):
        super().__init__()
        # Internal state variables (not the State model, just Python vars)
        self._task_id = 1
        self._episode_id = None
        self._step_count = 0
        self._email_index = 0
        self._total_reward = 0.0
        self._current_emails = []
        self._task_description = ""

    # ── reset() ─────────────────────────────────────────────────────────
    # Called at the start of each episode (each new "game").
    # Must return an Observation.
    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None, **kwargs) -> EmailObservation:
        """
        Start a fresh episode.
        
        'seed' lets us make random choices reproducible (same seed = same emails).
        'episode_id' is optional — we'll generate one if not provided.
        'task_id' can be passed in kwargs to choose which task (1, 2, or 3).
        """
        # Reset all internal variables
        self._episode_id = episode_id or str(uuid.uuid4())
        self._step_count = 0
        self._email_index = 0
        self._total_reward = 0.0

        # Which task are we running? Default to task 1.
        self._task_id = int(kwargs.get("task_id", 1))

        # Set up the email list based on task
        if self._task_id == 1:
            self._current_emails = list(TASK_1_EMAILS)
            self._task_description = (
                "TASK 1 (Easy): Classify each email as 'spam', 'normal', or 'urgent'. "
                "Also set priority as 'high', 'medium', or 'low'."
            )
        elif self._task_id == 2:
            self._current_emails = list(TASK_2_EMAILS)
            self._task_description = (
                "TASK 2 (Medium): Classify each email correctly. "
                "Be careful — some are tricky. Label as 'spam'/'normal'/'urgent', "
                "priority as 'high'/'medium'/'low'."
            )
        else:
            self._current_emails = list(TASK_3_EMAILS)
            self._task_description = (
                "TASK 3 (Hard): Classify each email AND write a short response suggestion. "
                "Label: 'spam'/'normal'/'urgent'. Priority: 'high'/'medium'/'low'. "
                "Response: 1-2 sentence reply (leave blank for spam)."
            )

        # Optionally shuffle for variety if seed given
        if seed is not None:
            random.seed(seed)
            random.shuffle(self._current_emails)

        # Return the FIRST email as the initial observation
        first_email = self._current_emails[0]
        return EmailObservation(
            email_subject=first_email["subject"],
            email_body=first_email["body"],
            email_sender=first_email["sender"],
            task_description=self._task_description,
            feedback="Episode started. Process the email above.",
            emails_remaining=len(self._current_emails),
            done=False,
            reward=0.0,
        )

    # ── step() ──────────────────────────────────────────────────────────
    # Called every time the agent takes an action.
    # Must return an Observation (which includes reward and done flag).
    def step(self, action: EmailAction, timeout_s=None, **kwargs) -> EmailObservation:
        """
        Process one agent action.
        
        The agent passes in its EmailAction (label + priority + response).
        We grade it, give a reward, and return the NEXT email (or done=True if finished).
        """
        self._step_count += 1
        current_email = self._current_emails[self._email_index]
        
        # ── Grade the action ──────────────────────────────────────────
        reward = 0.0
        feedback_parts = []

        # Grade label (worth 0.4 points)
        agent_label = action.label.strip().lower()
        correct_label = current_email["correct_label"]
        if agent_label == correct_label:
            reward += 0.4
            feedback_parts.append(f"✅ Correct label '{agent_label}' (+0.4)")
        else:
            feedback_parts.append(f"❌ Wrong label '{agent_label}' (expected '{correct_label}') (+0.0)")

        # Grade priority (worth 0.3 points)
        agent_priority = action.priority.strip().lower()
        correct_priority = current_email["correct_priority"]
        if agent_priority == correct_priority:
            reward += 0.3
            feedback_parts.append(f"✅ Correct priority '{agent_priority}' (+0.3)")
        else:
            feedback_parts.append(f"❌ Wrong priority '{agent_priority}' (expected '{correct_priority}') (+0.0)")

        # Grade response (only in Task 3, worth 0.3 points)
        if self._task_id == 3:
            keywords = current_email.get("expected_response_keywords", [])
            if correct_label == "spam":
                # For spam, we want an EMPTY response
                if not action.response.strip():
                    reward += 0.3
                    feedback_parts.append("✅ Correctly left response blank for spam (+0.3)")
                else:
                    feedback_parts.append("❌ Should leave response blank for spam (+0.0)")
            elif keywords:
                # Check if the response contains relevant keywords
                response_lower = action.response.lower()
                matched = sum(1 for kw in keywords if kw in response_lower)
                response_score = (matched / len(keywords)) * 0.3
                reward += response_score
                feedback_parts.append(
                    f"📝 Response matched {matched}/{len(keywords)} keywords (+{response_score:.1f})"
                )
            else:
                # Any non-empty response is fine
                if action.response.strip():
                    reward += 0.3
                    feedback_parts.append("✅ Provided a response (+0.3)")

        # Clamp reward to [0.0, 1.0]
        reward = min(max(reward, 0.0), 1.0)
        self._total_reward += reward

        # ── Move to next email ────────────────────────────────────────
        self._email_index += 1
        feedback = " | ".join(feedback_parts) + f" | Step reward: {reward:.2f}"

        # Are we done? (Processed all emails)
        done = self._email_index >= len(self._current_emails)

        if done:
            # Episode over — return final summary observation
            avg_reward = self._total_reward / len(self._current_emails)
            return EmailObservation(
                email_subject="[EPISODE COMPLETE]",
                email_body=f"All emails processed! Average score: {avg_reward:.2f}/1.00",
                email_sender="system",
                task_description=self._task_description,
                feedback=feedback + f" | FINAL SCORE: {avg_reward:.2f}",
                emails_remaining=0,
                done=True,
                reward=reward,
            )
        else:
            # Return next email
            next_email = self._current_emails[self._email_index]
            return EmailObservation(
                email_subject=next_email["subject"],
                email_body=next_email["body"],
                email_sender=next_email["sender"],
                task_description=self._task_description,
                feedback=feedback,
                emails_remaining=len(self._current_emails) - self._email_index,
                done=False,
                reward=reward,
            )

    # ── state property ───────────────────────────────────────────────────
    # Returns a snapshot of the current internal state.
    # Useful for debugging and for OpenEnv's spec compliance.
    @property
    def state(self) -> EmailState:
        return EmailState(
            episode_id=self._episode_id,
            step_count=self._step_count,
            task_id=self._task_id,
            total_reward=self._total_reward,
            emails_done=self._email_index,
        )