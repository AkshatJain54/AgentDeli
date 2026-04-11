---
title: Delivery Routing Env
emoji: 🚴
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
tags:
 - openenv
---
# DeliveryEnv — Last-Mile Delivery Routing Environment
**OpenEnv × Meta × HuggingFace Hackathon Submission**
A real-world RL environment where an LLM agent must optimally assign riders to shops and order clusters, minimising total travel distance across a dynamic city map. Inspired by how Swiggy, Blinkit, Zepto, and Dunzo dispatch riders every second.
## Environment ID
`delivery-routing-v1`
## Observation Space
At each step the agent receives:
* `orders`: List of N customer coordinates (x, y) in km — indexed order_1..order_N
* `shops`: List of N shop coordinates (x, y) in km — indexed shop_1..shop_N
* `riders`: List of N rider coordinates (x, y) in km — indexed rider_A..rider_Z
* `task_name`: "easy" | "medium" | "hard"
* `n_entities`: N (equal count for all three lists)
* `cluster_radius`: 1.0 km (fixed constant)
* `step`: current step number
* `last_action_error`: error string from last action, or null
## Action Space
```json
{
 "assignments": [
   {
     "rider_id": "rider_A",
     "shop_ids": ["shop_2"],
     "order_ids": ["order_5", "order_6"],
     "route": ["shop_2", "order_5", "order_6"]
   }
 ],
 "rationale": "brief one-line explanation"
}
```
**Rules:**
1. Every order assigned to exactly one rider
2. Shops appear in route BEFORE their orders
3. Cluster nearby orders (within 1 km) — serve with ONE rider
4. When shop regions overlap, choose fewer-riders config, then lower distance
5. Route: shops first (nearest-neighbor), then orders (nearest-neighbor)
R = 0.35 × coverage_score
0.30 × distance_penalty
0.15 × rider_penalty
0.15 × batch_bonus
0.05 × conflict_penalty
R ∈ [0.0, 1.0]. Episode score = mean(R) across all steps.
| Component | Formula | Weight |
|-----------|---------|--------|
| coverage_score | orders_covered / N | α = 0.35 |
| distance_penalty | total_km / max_possible_km | β = 0.30 |
| rider_penalty | riders_used / N | γ = 0.15 |
| batch_bonus | avg_orders_per_rider / max_batch | δ = 0.15 |
| conflict_penalty | unresolved / total_conflicts | ε = 0.05 |
## Tasks
| Task ID | Difficulty | N | Description |
|---------|-----------|---|-------------|
| greedy_single_dispatch | Easy | 5 | No clustering. Assign nearest rider to each shop. Score 1.0 if distance ≤ 110% optimal. |
| batch_routing_clusters | Medium | 10 | 2-3 clear clusters. Must batch per rider. Score 1.0 for correct batching + minimal riders. |
| conflict_optimal_routing | Hard | 10 | Overlapping shop regions. Full conflict resolution required. Score 1.0 for optimal region + minimal riders. |
## Conflict Resolution (Hard Task)
When two shop regions share common shops:
1. **Fewer riders wins** — prefer the region letting one rider serve all shops + orders in same order region
2. **Lower distance wins** — if rider count ties, prefer lower total internal shop distance
**Example:** Regions {shop_2, shop_5} and {shop_5, shop_6} both contain shop_5. If {shop_5, shop_6} allows one rider to handle both shops and orders 5&6 (same order region), while {shop_2, shop_5} needs two riders → choose {shop_5, shop_6}.
## Baseline Scores
| Policy | Easy | Medium | Hard |
|--------|------|--------|------|
| Random | ~0.15 | ~0.15 | ~0.10 |
| Greedy | ~0.60 | ~0.55 | ~0.50 |
| Optimal | ~0.90 | ~0.88 | ~0.85 |
## API Endpoints
* `GET /` — Welcome + endpoint listing
* `GET /health` — Health check → `{"status": "ok"}`
* `POST /reset?task_name=easy` — Start new episode → observation
* `POST /step` — Submit DeliveryAction → observation + reward + done
* `GET /state` — Current environment state
## Setup
```bash
# Docker
docker build -t delivery-env .
docker run -p 7860:7860 delivery-env
# Local
pip install -r requirements.txt
python app.py
```
## Environment Variables
API_BASE_URL=https://router.huggingface.co/v1
MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
HF_TOKEN=your_token_here
## Run Inference
```bash
python inference.py
```
