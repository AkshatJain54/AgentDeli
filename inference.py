import asyncio
import os
import json
from typing import List, Optional
from openai import OpenAI
import httpx

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or "dummy"
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")

TASKS = [
   ("greedy_single_dispatch", "easy", 5),
   ("batch_routing_clusters", "medium", 8),
   ("conflict_optimal_routing", "hard", 10),
]

SYSTEM_PROMPT = """You are a last-mile delivery routing agent.
You receive coordinates of orders, shops, and riders (all in km).
Produce a routing plan minimising total distance and rider count.

Rules:
1. Every order must be assigned to exactly one rider.
2. Each shop must be visited BEFORE its orders are delivered.
3. Cluster nearby orders (within 1 km) — serve with ONE rider.
4. When two shop regions overlap, choose the one with fewer riders needed. If tied on riders, choose lower total internal shop distance.
5. Route per rider: shops FIRST (nearest-neighbor), then orders (nearest-neighbor).

Respond with ONLY valid JSON — no markdown, no explanation:
{
 "assignments": [
   {
     "rider_id": "rider_A",
     "shop_ids": ["shop_2"],
     "order_ids": ["order_5", "order_6"],
     "route": ["shop_2", "order_5", "order_6"]
   }
 ],
 "rationale": "one-line explanation"
}"""

def log_start(task, env, model):
   print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step, action, reward, done, error):
   action_str = json.dumps(action) if isinstance(action, dict) else str(action)
   action_str = action_str.replace('\n', ' ')
   error_val = error if error else "null"
   print(f"[STEP] step={step} action={action_str} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success, steps, score, rewards):
   rewards_str = ",".join(f"{r:.2f}" for r in rewards)
   print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

def build_user_prompt(obs: dict, history: List[str]) -> str:
   orders = obs.get("orders", [])
   shops = obs.get("shops", [])
   riders = obs.get("riders", [])
  
   orders_str = "\n".join(f"  order_{i+1}: ({o['x']:.2f}, {o['y']:.2f}) km" for i, o in enumerate(orders))
   shops_str = "\n".join(f"  shop_{i+1}: ({s['x']:.2f}, {s['y']:.2f}) km" for i, s in enumerate(shops))
   riders_str = "\n".join(f"  rider_{chr(65+i)}: ({r['x']:.2f}, {r['y']:.2f}) km" for i, r in enumerate(riders))
  
   history_str = "\n".join(history[-3:]) if history else "None"
   error_str = f"\nLast error: {obs.get('last_action_error')}" if obs.get("last_action_error") else ""
  
   return f"""Step {obs.get('step', 1)} | Task: {obs.get('task_name')} | N = {obs.get('n_entities')}

ORDER ADDRESSES:
{orders_str}

SHOP LOCATIONS:
{shops_str}

RIDER POSITIONS:
{riders_str}

RECENT HISTORY:
{history_str}{error_str}

Produce your routing plan now."""

def get_model_action(client: OpenAI, obs: dict, history: List[str]) -> dict:
   user_prompt = build_user_prompt(obs, history)
   try:
       completion = client.chat.completions.create(
           model=MODEL_NAME,
           messages=[
               {"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": user_prompt},
           ],
           temperature=0.3,
           max_tokens=1000,
           stream=False,
       )
       text = (completion.choices[0].message.content or "").strip()
       text = text.replace("```json", "").replace("```", "").strip()
       return json.loads(text)
   except Exception as e:
       print(f"[DEBUG] Model error: {e}", flush=True)
       n = obs.get("n_entities", 5)
       return {
           "assignments": [
               {
                   "rider_id": f"rider_{chr(65+i)}",
                   "shop_ids": [f"shop_{i+1}"],
                   "order_ids": [f"order_{i+1}"],
                   "route": [f"shop_{i+1}", f"order_{i+1}"]
               }
               for i in range(n)
           ],
           "rationale": "fallback one-to-one assignment"
       }

async def run_task(client: OpenAI, http_client: httpx.AsyncClient, task_name: str, task_difficulty: str, max_steps: int):
   BENCHMARK = "delivery-routing-v1"
   rewards = []
   steps_taken = 0
   score = 0.0
   success = False
   history = []
  
   log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
  
   try:
       reset_resp = await http_client.post(f"{ENV_BASE_URL}/reset", params={"task_name": task_difficulty})
       obs = reset_resp.json()
       if "observation" in obs:
           obs = obs["observation"]
          
       done = False
       for step in range(1, max_steps + 1):
           if done:
               break
              
           action_dict = get_model_action(client, obs, history)
           step_resp = await http_client.post(f"{ENV_BASE_URL}/step", json=action_dict, timeout=30.0)
           step_result = step_resp.json()
          
           reward = float(step_result.get("reward", 0.0))
           done = step_result.get("done", False)
           error = step_result.get("info", {}).get("error", None)
          
           new_obs = step_result.get("observation", obs)
           if isinstance(new_obs, dict):
               obs = new_obs
              
           rewards.append(reward)
           steps_taken = step
           log_step(step=step, action=action_dict, reward=reward, done=done, error=error)
           history.append(f"Step {step}: reward={reward:.2f}")
          
           if done:
               break
              
       score = sum(rewards) / len(rewards) if rewards else 0.0
       score = min(max(score, 0.0), 1.0)
       success = score >= 0.1
      
   except Exception as e:
       print(f"[DEBUG] Task error: {e}", flush=True)
   finally:
       log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
      
   return score

async def main():
   client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
   async with httpx.AsyncClient(timeout=60.0) as http_client:
       for task_name, task_difficulty, max_steps in TASKS:
           await run_task(client, http_client, task_name, task_difficulty, max_steps)

if __name__ == "__main__":
   asyncio.run(main())
