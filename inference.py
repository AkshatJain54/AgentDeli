"""
Baseline inference script for AgentDeli.
Uses OpenAI client to run agent against all four tasks.
Emits EXACT [START] / [STEP] / [END] structured stdout logs.
Must complete in < 20 minutes.
"""
import os
import sys
import json
import time

from openai import OpenAI

from delivery_env.env import DeliveryEnv
from delivery_env.generator import compute_greedy_action
from delivery_env.models import DeliveryAction

from graders.easy import grade as grade_easy
from graders.medium import grade as grade_medium
from graders.hard import grade as grade_hard
from graders.super_hard import grade as grade_super_hard

# --------------------------------------------------------------------------- #
# Client / config
# --------------------------------------------------------------------------- #

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

TASKS = ["easy", "medium", "hard", "super_hard"]
GRADERS = {
    "easy": grade_easy,
    "medium": grade_medium,
    "hard": grade_hard,
    "super_hard": grade_super_hard,
}


# --------------------------------------------------------------------------- #
# LLM action (falls back to greedy on any failure)
# --------------------------------------------------------------------------- #

def get_llm_action(obs_dict: dict, task: str) -> dict:
    """Use LLM to decide action. Falls back to greedy dict if LLM fails or returns garbage."""
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
            base_url=os.environ.get("API_BASE_URL", "https://api.openai.com/v1"),
        )
        prompt = (
            f"You are a delivery routing agent. Task difficulty: {task}. "
            f"You have {len(obs_dict['riders'])} riders, "
            f"{len(obs_dict['shops'])} shops, "
            f"{len(obs_dict['undelivered_orders'])} undelivered orders. "
            f"Assign each rider to exactly one shop and its orders. "
            f"Respond ONLY in JSON (no markdown): "
            f'{{\"assignments\": {{\"rider_id\": {{\"shop_id\": \"shop_X\", \"order_ids\": [\"order_Y\"]}}}}}}. '
            f"Available riders: {[r['id'] for r in obs_dict['riders']]}. "
            f"Shops and their orders: {[{'id': s['id'], 'orders': s['order_ids']} for s in obs_dict['shops']]}."
        )
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=600,
        )
        text = response.choices[0].message.content.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        data = json.loads(text)
        result = data.get("assignments", {})
        if isinstance(result, dict) and result:
            return result
    except Exception:
        pass
    return {}  # Signal to caller: use greedy fallback


# --------------------------------------------------------------------------- #
# Single task run
# --------------------------------------------------------------------------- #

def run_task(task: str) -> dict:
    env = DeliveryEnv()
    obs = env.reset(task=task)

    # [START] — EXACT required format
    start_log = {
        "task": task,
        "n_entities": len(obs.orders),
        "n_orders": len(obs.orders),
        "n_shops": len(obs.shops),
        "n_riders": len(obs.riders),
        "difficulty": obs.difficulty,
    }
    print(f"[START] {json.dumps(start_log)}", flush=True)

    episode_rewards = []
    step = 0
    done = False
    total_delivered = 0

    while not done and step < 20:
        step += 1

        # Build obs dict for LLM prompt
        obs_dict = {
            "orders": [
                {"id": o.id, "x": o.position.x, "y": o.position.y}
                for o in obs.orders
            ],
            "shops": [
                {"id": s.id, "order_ids": s.order_ids}
                for s in obs.shops
            ],
            "riders": [
                {"id": r.id}
                for r in obs.riders
                if r.available
            ],
            "undelivered_orders": obs.undelivered_orders,
        }

        # Try LLM, fall back to greedy
        llm_assignments = get_llm_action(obs_dict, task)
        if not llm_assignments:
            llm_assignments = compute_greedy_action(env._state)

        action = DeliveryAction(assignments=llm_assignments)
        obs, reward, done, info = env.step(action)

        total_delivered = reward.orders_delivered
        episode_rewards.append(reward.value)

        # [STEP] — EXACT required format
        step_log = {
            "step": step,
            "action": {"assignments": list(llm_assignments.keys())},
            "reward": round(reward.value, 4),
            "obs": {
                "delivered": reward.orders_delivered,
                "total": reward.orders_total,
                "drill": reward.drills_taken,
                "accuracy": round(reward.accuracy, 2),
            },
        }
        print(f"[STEP] {json.dumps(step_log)}", flush=True)

    # Grade the episode
    all_orders = env._state.get("orders", [])
    episode_data = {
        "orders_delivered": total_delivered,
        "orders_total": len(all_orders),
        "riders_used": len(
            [
                a
                for a in env._state.get("assignments", {}).values()
                if a.get("shop_id")
            ]
        ),
        "n_riders": len(env._state.get("riders", [])),
        "drills_taken": obs.current_drill,
        "absolute_riders": obs.absolute_riders,
    }

    grader = GRADERS[task]
    final_score = grader(episode_data)

    # [END] — EXACT required format
    end_log = {
        "score": round(final_score, 4),
        "accuracy": round(
            (total_delivered / max(len(all_orders), 1)) * 100, 2
        ),
        "drills": obs.current_drill,
        "difficulty": task,
        "riders_used": episode_data["riders_used"],
        "absolute_riders": obs.absolute_riders,
    }
    print(f"[END] {json.dumps(end_log)}", flush=True)

    return {"task": task, "score": final_score, "episode_data": episode_data}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    print("=== AgentDeli Baseline Inference ===", flush=True)
    results = {}

    for task in TASKS:
        print(f"\n--- Running task: {task} ---", flush=True)
        try:
            result = run_task(task)
            results[task] = result["score"]
        except Exception as e:
            print(f"[ERROR] Task {task} failed: {e}", flush=True)
            results[task] = 0.0
        time.sleep(0.5)

    print("\n=== FINAL SCORES ===", flush=True)
    for task, score in results.items():
        print(f"{task}: {score:.4f}", flush=True)

    return results


if __name__ == "__main__":
    main()
