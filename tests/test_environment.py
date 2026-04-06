"""
tests/test_environment.py
─────────────────────────────────────────────────────────────────────────────
Tests for our Email Triage Environment.

WHY TESTS?
  - Confirm reset() / step() / state work correctly
  - Catch bugs before deploying
  - The hackathon validator runs similar checks

RUN:  pytest tests/ -v
─────────────────────────────────────────────────────────────────────────────
"""

import sys
sys.path.insert(0, "server")  # Make sure Python can find server/environment.py

from server.environment import (
    EmailTriageEnvironment,
    EmailAction,
    EmailObservation,
    EmailState,
)


# ── Test 1: Basic reset ──────────────────────────────────────────────────────
def test_reset_returns_observation():
    """reset() should return an EmailObservation with an email in it."""
    env = EmailTriageEnvironment()
    obs = env.reset(task_id=1)
    
    # Check it's the right type
    assert isinstance(obs, EmailObservation)
    # Check it's not done yet (we just started!)
    assert obs.done == False
    # Check there's actually an email
    assert len(obs.email_subject) > 0
    assert obs.emails_remaining == 3  # Task 1 has 3 emails

    print("✅ test_reset_returns_observation passed")


# ── Test 2: Correct action gets high reward ──────────────────────────────────
def test_correct_action_gets_reward():
    """A correct label + priority should earn reward > 0.5."""
    env = EmailTriageEnvironment()
    env.reset(task_id=1)
    
    # Task 1, email 1 is spam (the lottery email)
    # Give the correct answer
    action = EmailAction(label="spam", priority="low", response="")
    obs = env.step(action)
    
    # Should get at least 0.7 (0.4 for label + 0.3 for priority)
    assert obs.reward >= 0.7, f"Expected reward >= 0.7, got {obs.reward}"
    print(f"✅ test_correct_action_gets_reward passed (reward={obs.reward})")


# ── Test 3: Wrong action gets zero reward ────────────────────────────────────
def test_wrong_action_gets_zero():
    """A completely wrong answer should earn 0.0 reward."""
    env = EmailTriageEnvironment()
    env.reset(task_id=1)
    
    # Task 1, email 1 is spam — but we say it's urgent with high priority
    action = EmailAction(label="urgent", priority="high", response="")
    obs = env.step(action)
    
    assert obs.reward == 0.0, f"Expected 0.0, got {obs.reward}"
    print(f"✅ test_wrong_action_gets_zero passed (reward={obs.reward})")


# ── Test 4: Episode completes after all emails ───────────────────────────────
def test_episode_completes():
    """After processing all emails, done should be True."""
    env = EmailTriageEnvironment()
    env.reset(task_id=1)  # Task 1 has 3 emails
    
    # Process all 3 emails
    for i in range(3):
        obs = env.step(EmailAction(label="spam", priority="low"))
    
    # After 3 steps, should be done
    assert obs.done == True, "Episode should be done after all emails"
    print("✅ test_episode_completes passed")


# ── Test 5: State is correct ─────────────────────────────────────────────────
def test_state_tracking():
    """state property should correctly track steps and task_id."""
    env = EmailTriageEnvironment()
    env.reset(task_id=2)
    
    state = env.state
    assert isinstance(state, EmailState)
    assert state.task_id == 2
    assert state.step_count == 0
    assert state.emails_done == 0
    
    # Take one step
    env.step(EmailAction(label="normal", priority="medium"))
    state = env.state
    assert state.step_count == 1
    assert state.emails_done == 1
    
    print("✅ test_state_tracking passed")


# ── Test 6: Task 3 response grading ─────────────────────────────────────────
def test_task3_response_grading():
    """Task 3 should grade the response field."""
    env = EmailTriageEnvironment()
    env.reset(task_id=3)
    
    # Task 3, email 1 is an urgent contract renewal
    # correct_label="urgent", keywords=["review", "sign", "contract", "confirm"]
    action = EmailAction(
        label="urgent",
        priority="high",
        response="Please review and sign the contract to confirm renewal."
        # Contains: review, sign, contract, confirm — should get full score
    )
    obs = env.step(action)
    
    # Should get full reward: 0.4 + 0.3 + 0.3 = 1.0
    assert obs.reward >= 0.9, f"Expected reward ~1.0, got {obs.reward}"
    print(f"✅ test_task3_response_grading passed (reward={obs.reward})")


# ── Test 7: Can reset and start fresh ────────────────────────────────────────
def test_can_reset_midway():
    """Environment should reset cleanly even mid-episode."""
    env = EmailTriageEnvironment()
    env.reset(task_id=1)
    env.step(EmailAction(label="spam", priority="low"))  # Take 1 step
    
    # Now reset again
    obs = env.reset(task_id=2)
    state = env.state
    
    # Should be fresh state
    assert state.step_count == 0
    assert state.emails_done == 0
    assert state.task_id == 2
    assert obs.done == False
    
    print("✅ test_can_reset_midway passed")


# ── Run all tests manually ───────────────────────────────────────────────────
if __name__ == "__main__":
    test_reset_returns_observation()
    test_correct_action_gets_reward()
    test_wrong_action_gets_zero()
    test_episode_completes()
    test_state_tracking()
    test_task3_response_grading()
    test_can_reset_midway()
    print("\n🎉 All tests passed!")