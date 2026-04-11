(Get-Content README.md) -replace 'colorTo:.*', 'colorTo: blue' | Set-Content README.md
title: AgentDeli
emoji: 🚚
colorFrom: indigo
colorTo: cyan
sdk: docker
pinned: false
tags:
  - openenv
  - delivery
  - routing
  - logistics
  - reinforcement-learning
---

# 🚚 AgentDeli — Adaptive Last-Mile Delivery Routing Environment

**OpenEnv × Meta × HuggingFace Hackathon Submission**

AgentDeli is a real-world AI logistics environment where an agent learns to optimally assign delivery riders to shops and customer order addresses on a 10×10 km city grid. It simulates how platforms like Swiggy, Blinkit, and DoorDash dispatch riders every second.

---

## Environment ID

`AgentDeli`

---

## Observation Space

```python
DeliveryObservation:
  orders:             List[OrderEntity]   # id, position(x,y), shop_id
  shops:              List[ShopEntity]    # id, position(x,y), order_ids
  riders:             List[RiderEntity]   # id, position(x,y), available
  order_regions:      List[Region]        # circular clusters of orders
  shop_regions:       List[Region]        # circular clusters of shops
  assignments:        Dict[rider_id, {shop_id, order_ids}]
  delivered_orders:   List[str]
  undelivered_orders: List[str]
  current_drill:      int
  current_step:       int
  difficulty:         str                 # easy | medium | hard | super_hard
  absolute_riders:    int                 # hidden minimum riders (always 1km)
  episode_score:      float               # 0.0 – 1.0
  accuracy:           float               # 0–100 %
```

---

## Action Space

```json
{
  "assignments": {
    "rider_0": { "shop_id": "shop_2", "order_ids": ["order_5", "order_6"] },
    "rider_1": { "shop_id": "shop_0", "order_ids": ["order_1"] }
  }
}
```

---

## Reward Function

| Event | Reward |
|-------|--------|
| Each order delivered | +0.30 |
| Each rider used efficiently | +0.10 |
| Each idle rider (orders remain) | −0.10 |
| Each order still undelivered | −0.20 |
| All orders in exactly 1 drill | +0.20 bonus |
| Extra drill penalty | −0.05 × (drills − 1) |

**Episode score** (0.0 – 1.0):
```
score = (delivered/total) × 0.6
      + (riders_saved/total_riders) × 0.2
      + (1/drills) × 0.2
```

---

## Tasks & Difficulty

| Task | Rider Ratio | Region Radius | Description |
|------|-------------|---------------|-------------|
| `easy` | ≥ 100% of minimum | 1.0 km | Baseline. All orders deliverable in 1 drill. |
| `medium` | 45–99% of minimum | 1.5 km | Some orders may need a second drill. |
| `hard` | 20–44% of minimum | 2.0 km | Multi-drill expected. |
| `super_hard` | < 20% of minimum | 2.5 km | Maximum challenge — any delivery is a win. |

Thresholds adapt over episodes using LLM reasoning stored in `agent_memory.json`.

---

## Drill Logic

- **Drill 1**: Riders pick up from shops → deliver to order addresses. Undelivered orders remain.
- **Drill 2+**: Positions of *delivered* order addresses become new rider start positions. Re-run full algorithm on remaining orders.
- Repeat until all orders delivered or no progress in a drill.

---

## Circular Region Clustering

Regions are computed using a pure-Python seed-expand algorithm (no sklearn):
1. Find entity with most neighbors within radius.
2. Expand circle around seed to collect all entities within radius.
3. Compute centroid → true center of region.
4. Repeat for unassigned entities.

---

## Baseline Scores

| Policy | Easy | Medium | Hard | Super Hard |
|--------|------|--------|------|-----------|
| Greedy | ~0.72 | ~0.58 | ~0.42 | ~0.20 |
| LLM-assisted | ~0.80 | ~0.65 | ~0.50 | ~0.25 |

---

## Setup

```bash
# Docker (production)
docker build -t agent-deli .
docker run -p 7860:7860 agent-deli

# Local development
pip install -r requirements.txt
python app.py        # Gradio UI
python inference.py  # Baseline inference
```

## Environment Variables (set in HF Space settings)

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI-compatible API key | `dummy` |
| `API_BASE_URL` | API base URL | `https://api.openai.com/v1` |
| `MODEL_NAME` | Model for LLM actions | `gpt-4o-mini` |
| `HF_TOKEN` | Hugging Face token | — |

---

## File Structure

```
AgentDeli/
├── app.py                  # Gradio interactive UI  (port 7860)
├── inference.py            # Baseline inference script
├── openenv.yaml            # Environment spec
├── agent_memory.json       # Adaptive difficulty memory
├── requirements.txt
├── Dockerfile
├── delivery_env/
│   ├── __init__.py
│   ├── env.py              # DeliveryEnv (reset / step / state)
│   ├── models.py           # Pydantic models
│   ├── generator.py        # Clustering + assignment algorithms
│   └── server.py           # FastAPI server
└── graders/
    ├── easy.py
    ├── medium.py
    ├── hard.py
    └── super_hard.py
```
