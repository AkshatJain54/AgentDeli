"""
Baseline inference script for AgentDeli.
MANDATORY for hackathon. Emits [START]/[STEP]/[END] to stdout.
Must complete in < 20 minutes.
"""
import os
import sys
import json
import time

os.environ.setdefault("OPENAI_API_KEY", "dummy")
os.environ.setdefault("API_BASE_URL", "https://api.openai.com/v1")
os.environ.setdefault("MODEL_NAME", "gpt-4o-mini")

from delivery_env.env import DeliveryEnv
from delivery_env.models import DeliveryAction
from graders.easy import grade as grade_easy
from graders.medium import grade as grade_medium
from graders.hard import grade as grade_hard
from graders.super_hard import grade as grade_super_hard

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

TASKS = ["easy", "medium", "hard", "super_hard"]
GRADERS = {
    "easy": grade_easy,
    "medium": grade_medium,
    "hard": grade_hard,
    "super_hard": grade_super_hard,
}


def get_llm_action(obs, env_instance) -> dict:
    """Try LLM action; fall back to greedy on any failure."""
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
            base_url=os.environ.get("API_BASE_URL", "https://api.openai.com/v1"),
        )
        shops_info = [{"id": s.id, "orders": s.order_ids} for s in obs.shops]
        riders_info = [r.id for r in obs.riders if r.available]
        undelivered = obs.undelivered_orders
        prompt = (
            f"Delivery routing task: {obs.difficulty}. "
            f"Assign riders to shops and their orders. "
            f"Riders: {riders_info}. "
            f"Shops and their orders: {shops_info}. "
            f"Undelivered orders: {undelivered}. "
            f'Respond ONLY in JSON: {{"assignments": {{"rider_id": '
            f'{{"shop_id": "shop_X", "order_ids": ["order_Y"]}}}}}}.'
        )
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
        )
        text = resp.choices[0].message.content.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        result = json.loads(text).get("assignments", {})
        if isinstance(result, dict) and result:
            return result
    except Exception:
        pass
    return env_instance.compute_action_from_state()


def run_task(task: str) -> dict:
    env = DeliveryEnv()
    obs = env.reset(task=task)

    start_log = {
        "task": task,
        "n_entities": len(obs.orders),
        "n_orders": len(obs.orders),
        "n_shops": len(obs.shops),
        "n_riders": len(obs.riders),
        "difficulty": obs.difficulty,
    }
    print(f"[START] {json.dumps(start_log)}", flush=True)

    done = False
    step = 0
    last_reward = None

    while not done and step < 25:
        step += 1
        assignments = get_llm_action(obs, env)
        if not assignments:
            assignments = env.compute_action_from_state()
        action = DeliveryAction(assignments=assignments)
        obs, reward, done, info = env.step(action)
        last_reward = reward

        step_log = {
            "step": step,
            "action": {"n_assignments": len(assignments)},
            "reward": round(reward.value, 4),
            "obs": {
                "delivered": reward.orders_delivered,
                "total": reward.orders_total,
                "drill": reward.drills_taken,
                "accuracy": round(reward.accuracy, 2),
            },
        }
        print(f"[STEP] {json.dumps(step_log)}", flush=True)

    ep_data = {
        "orders_delivered": last_reward.orders_delivered if last_reward else 0,
        "orders_total": last_reward.orders_total if last_reward else len(obs.orders),
        "riders_used": last_reward.riders_used if last_reward else 0,
        "n_riders": len(obs.riders),
        "drills_taken": obs.current_drill,
        "absolute_riders": obs.absolute_riders,
    }

    score = GRADERS[task](ep_data)
    accuracy = (ep_data["orders_delivered"] / max(ep_data["orders_total"], 1)) * 100.0

    end_log = {
        "score": round(score, 4),
        "accuracy": round(accuracy, 2),
        "drills": obs.current_drill,
        "difficulty": task,
        "riders_used": ep_data["riders_used"],
        "absolute_riders": obs.absolute_riders,
    }
    print(f"[END] {json.dumps(end_log)}", flush=True)
    return {"task": task, "score": score}


def main():
    print("=== AgentDeli Baseline Inference ===", flush=True)
    results = {}
    for task in TASKS:
        print(f"\n--- Task: {task} ---", flush=True)
        try:
            r = run_task(task)
            results[task] = r["score"]
        except Exception as e:
            print(f"[ERROR] Task {task} failed: {e}", flush=True)
            results[task] = 0.0
        time.sleep(0.3)

    print("\n=== FINAL SCORES ===", flush=True)
    for t, sc in results.items():
        print(f"{t}: {sc:.4f}", flush=True)


if __name__ == "__main__":
    main()
