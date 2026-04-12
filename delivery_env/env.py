"""
DeliveryEnv — OpenEnv-compliant last-mile delivery routing environment.
Implements reset(), step(), state() interfaces.
Lazy OpenAI client — never crashes at import time.
"""
import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    DeliveryObservation, DeliveryAction, StepReward,
    OrderEntity, ShopEntity, RiderEntity, Region, Position,
)
from .generator import (
    build_circular_regions,
    resolve_conflicts_and_match,
    compute_absolute_riders,
    assign_riders_to_shops,
    compute_delivery_results,
    generate_random_positions,
    get_city_km_bounds,
    euclidean_km,
)

MEMORY_FILE = "agent_memory.json"


def load_memory() -> Dict:
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "total_episodes": 0,
        "avg_accuracy": 0.0,
        "difficulty_thresholds": {
            "easy_min_ratio": 1.0,
            "medium_min_ratio": 0.45,
            "hard_min_ratio": 0.20,
        },
        "radius_config": {
            "easy": 1.0,
            "medium": 1.5,
            "hard": 2.0,
            "super_hard": 2.5,
        },
        "episodes": [],
    }


def save_memory(mem: Dict) -> None:
    try:
        with open(MEMORY_FILE, "w") as f:
            json.dump(mem, f, indent=2)
    except Exception:
        pass


class DeliveryEnv:
    """OpenEnv-compliant adaptive delivery routing environment."""

    def __init__(self):
        self.memory = load_memory()
        self._state: Dict[str, Any] = {}
        # Lazy client — stored config only
        self._api_key = os.environ.get("OPENAI_API_KEY", "dummy")
        self._base_url = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
        self.model_name = os.environ.get("MODEL_NAME", "gpt-4o-mini")
        self.client = None  # created lazily

    def _get_client(self):
        if self.client is None:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self._api_key, base_url=self._base_url)
            except Exception:
                self.client = None
        return self.client

    # ------------------------------------------------------------------
    # Difficulty helpers
    # ------------------------------------------------------------------

    def _select_difficulty(self, n_riders: int, abs_riders: int) -> str:
        t = self.memory["difficulty_thresholds"]
        ratio = n_riders / max(abs_riders, 1)
        if ratio >= t["easy_min_ratio"]:
            return "easy"
        elif ratio >= t["medium_min_ratio"]:
            return "medium"
        elif ratio >= t["hard_min_ratio"]:
            return "hard"
        else:
            return "super_hard"

    def _get_radius(self, difficulty: str) -> float:
        return float(self.memory["radius_config"].get(difficulty, 1.0))

    # ------------------------------------------------------------------
    # reset()
    # ------------------------------------------------------------------

    def reset(
        self,
        task: str = "easy",
        n_orders: int = None,
        n_shops: int = None,
        n_riders: int = None,
        city: str = "Indore",
        seed_positions: dict = None,
    ) -> DeliveryObservation:
        """
        Reset environment.

        task          : easy / medium / hard / super_hard  (used by inference.py)
        n_orders      : total order count
        n_shops       : shop count (capped at n_orders)
        n_riders      : rider count
        city          : one of the 7 Indian cities
        seed_positions: {"orders": [(x,y)...], "shops": [...], "riders": [...]}
                        If provided, positions are used as-is instead of random.
        """
        # Default counts per task (for inference.py)
        task_counts = {
            "easy":       (10, 10, 12),
            "medium":     (10, 10,  5),
            "hard":       (15, 10,  4),
            "super_hard": (20, 10,  2),
        }
        def_o, def_s, def_r = task_counts.get(task, (10, 10, 10))
        if n_orders is None:
            n_orders = def_o
        if n_shops is None:
            n_shops = def_s
        if n_riders is None:
            n_riders = def_r

        n_orders = max(1, int(n_orders))
        n_shops = max(1, min(int(n_shops), n_orders))
        n_riders = max(1, int(n_riders))

        # Generate or use seed positions
        if seed_positions:
            orders_xy = list(seed_positions["orders"])[:n_orders]
            shops_xy = list(seed_positions["shops"])[:n_shops]
            riders_xy = list(seed_positions["riders"])[:n_riders]
        else:
            orders_xy = generate_random_positions(n_orders, city)
            shops_xy = generate_random_positions(n_shops, city)
            riders_xy = generate_random_positions(n_riders, city)

        # Assign shops to orders (each shop gets ≥1 order)
        shop_to_orders: Dict[int, List[int]] = {i: [] for i in range(n_shops)}
        order_to_shop: Dict[int, int] = {}

        # First pass: guarantee coverage — one order per shop
        indices = list(range(n_shops))
        random.shuffle(indices)
        for rank, si in enumerate(indices):
            oi = rank % n_orders
            if oi not in order_to_shop:
                shop_to_orders[si].append(oi)
                order_to_shop[oi] = si

        # Second pass: assign remaining uncovered orders
        for oi in range(n_orders):
            if oi not in order_to_shop:
                si = random.randint(0, n_shops - 1)
                shop_to_orders[si].append(oi)
                order_to_shop[oi] = si

        # Build entity objects
        orders: List[OrderEntity] = [
            OrderEntity(
                id=f"order_{i}",
                position=Position(x=orders_xy[i][0], y=orders_xy[i][1]),
                shop_id=f"shop_{order_to_shop[i]}",
            )
            for i in range(n_orders)
        ]
        shops: List[ShopEntity] = [
            ShopEntity(
                id=f"shop_{i}",
                position=Position(x=shops_xy[i][0], y=shops_xy[i][1]),
                order_ids=[f"order_{j}" for j in shop_to_orders[i]],
            )
            for i in range(n_shops)
        ]
        riders: List[RiderEntity] = [
            RiderEntity(
                id=f"rider_{i}",
                position=Position(x=riders_xy[i][0], y=riders_xy[i][1]),
                available=True,
            )
            for i in range(n_riders)
        ]

        # Phase 1: Absolute rider count (always 1km, hidden)
        abs_riders = compute_absolute_riders(
            [(o.position.x, o.position.y) for o in orders],
            [(s.position.x, s.position.y) for s in shops],
        )

        # Phase 2: Select difficulty
        if task in ("easy", "medium", "hard", "super_hard"):
            difficulty = task  # inference.py explicit override
        else:
            difficulty = self._select_difficulty(n_riders, abs_riders)

        radius = self._get_radius(difficulty)

        # Phase 3: Build regions with difficulty radius
        o_ents = [{"id": o.id, "x": o.position.x, "y": o.position.y} for o in orders]
        s_ents = [{"id": s.id, "x": s.position.x, "y": s.position.y} for s in shops]

        or_data = build_circular_regions(o_ents, radius)
        sr_data = build_circular_regions(s_ents, radius)

        order_regions = [
            Region(
                id=r["id"], center=Position(x=r["cx"], y=r["cy"]),
                radius=r["radius"], member_ids=r["members"],
                total_internal_distance=r["internal_dist"], region_type="order",
            )
            for r in or_data
        ]
        shop_regions = [
            Region(
                id=r["id"], center=Position(x=r["cx"], y=r["cy"]),
                radius=r["radius"], member_ids=r["members"],
                total_internal_distance=r["internal_dist"], region_type="shop",
            )
            for r in sr_data
        ]

        self._state = {
            "orders": orders,
            "shops": shops,
            "riders": riders,
            "order_regions": order_regions,
            "shop_regions": shop_regions,
            "delivered_orders": [],
            "undelivered_orders": [o.id for o in orders],
            "current_drill": 1,
            "current_step": 0,
            "difficulty": difficulty,
            "absolute_riders": abs_riders,
            "episode_score": 0.0,
            "accuracy": 0.0,
            "n_orders": n_orders,
            "n_shops": n_shops,
            "n_riders": n_riders,
            "radius": radius,
            "step_rewards": [],
            "assignments": {},
            "city": city,
            "or_data": or_data,
            "sr_data": sr_data,
            "o_ents": o_ents,
            "s_ents": s_ents,
        }

        return self._build_obs()

    # ------------------------------------------------------------------
    # step()
    # ------------------------------------------------------------------

    def step(
        self, action: DeliveryAction
    ) -> Tuple[DeliveryObservation, StepReward, bool, dict]:
        """Execute one delivery step (one drill)."""
        s = self._state
        s["current_step"] += 1
        assignments = action.assignments
        s["assignments"] = assignments

        newly_delivered: List[str] = []
        riders_used = 0
        idle_riders = 0

        for rid, asgn in assignments.items():
            shop_id = asgn.get("shop_id")
            order_ids = asgn.get("order_ids", [])
            if shop_id and order_ids:
                riders_used += 1
                for oid in order_ids:
                    if oid in s["undelivered_orders"]:
                        newly_delivered.append(oid)
                        s["undelivered_orders"].remove(oid)
                        s["delivered_orders"].append(oid)
            else:
                if s["undelivered_orders"]:
                    idle_riders += 1

        all_done = len(s["undelivered_orders"]) == 0

        # Compute step reward
        bd: Dict[str, float] = {
            "delivery": len(newly_delivered) * 0.30,
            "efficiency": riders_used * 0.10,
            "idle_penalty": -idle_riders * 0.10,
            "undelivered_penalty": -len(s["undelivered_orders"]) * 0.20,
        }
        if all_done and s["current_drill"] == 1:
            bd["single_drill_bonus"] = 0.20
        if s["current_drill"] > 1:
            bd["extra_drill_penalty"] = -(s["current_drill"] - 1) * 0.05

        reward_val = max(-1.0, min(1.0, sum(bd.values())))
        s["step_rewards"].append(reward_val)

        n_total = len(s["orders"])
        n_delivered = len(s["delivered_orders"])
        riders_saved = s["n_riders"] - riders_used

        episode_score = 0.0
        if all_done or not s["undelivered_orders"]:
            episode_score = min(1.0, max(0.0,
                (n_delivered / max(n_total, 1)) * 0.60
                + (max(0, riders_saved) / max(s["n_riders"], 1)) * 0.20
                + (1.0 / max(s["current_drill"], 1)) * 0.20
            ))

        accuracy = (n_delivered / max(n_total, 1)) * 100.0
        s["episode_score"] = episode_score
        s["accuracy"] = accuracy

        progress_made = len(newly_delivered) > 0
        done = all_done or (not progress_made) or s["current_drill"] >= 20

        if not done and progress_made:
            # DRILL LOGIC: delivered order positions → new rider positions
            s["current_drill"] += 1
            new_riders: List[RiderEntity] = []
            for oid in newly_delivered:
                for o in s["orders"]:
                    if o.id == oid:
                        new_riders.append(RiderEntity(
                            id=f"rider_from_{oid}",
                            position=Position(x=o.position.x, y=o.position.y),
                            available=True,
                        ))
            # Idle original riders remain available
            assigned_rider_ids = set(assignments.keys())
            idle_rider_objs = [
                r for r in s["riders"]
                if r.id not in assigned_rider_ids
                or not assignments.get(r.id, {}).get("shop_id")
            ]
            s["riders"] = new_riders + idle_rider_objs

            # Rebuild regions for remaining undelivered orders only
            remaining_ids = set(s["undelivered_orders"])
            rem_orders = [o for o in s["orders"] if o.id in remaining_ids]
            rem_shop_ids = {o.shop_id for o in rem_orders if o.shop_id}
            rem_shops = [sh for sh in s["shops"] if sh.id in rem_shop_ids]

            o_ents = [{"id": o.id, "x": o.position.x, "y": o.position.y} for o in rem_orders]
            s_ents = [{"id": sh.id, "x": sh.position.x, "y": sh.position.y} for sh in rem_shops]

            or_data = build_circular_regions(o_ents, s["radius"])
            sr_data = build_circular_regions(s_ents, s["radius"])

            s["order_regions"] = [
                Region(
                    id=r["id"], center=Position(x=r["cx"], y=r["cy"]),
                    radius=r["radius"], member_ids=r["members"],
                    total_internal_distance=r["internal_dist"], region_type="order",
                )
                for r in or_data
            ]
            s["shop_regions"] = [
                Region(
                    id=r["id"], center=Position(x=r["cx"], y=r["cy"]),
                    radius=r["radius"], member_ids=r["members"],
                    total_internal_distance=r["internal_dist"], region_type="shop",
                )
                for r in sr_data
            ]

        if done:
            self._post_episode_learning()

        reward = StepReward(
            value=reward_val,
            breakdown=bd,
            episode_score=episode_score,
            accuracy=accuracy,
            orders_delivered=n_delivered,
            orders_total=n_total,
            drills_taken=s["current_drill"],
            riders_used=riders_used,
            riders_saved=riders_saved,
        )
        info = {
            "difficulty": s["difficulty"],
            "absolute_riders": s["absolute_riders"],
            "newly_delivered": newly_delivered,
            "drill": s["current_drill"],
        }

        return self._build_obs(), reward, done, info

    # ------------------------------------------------------------------
    # state()
    # ------------------------------------------------------------------

    def state(self) -> dict:
        s = self._state
        return {
            "difficulty": s.get("difficulty", "unknown"),
            "current_drill": s.get("current_drill", 0),
            "current_step": s.get("current_step", 0),
            "n_orders": s.get("n_orders", 0),
            "n_shops": s.get("n_shops", 0),
            "n_riders": s.get("n_riders", 0),
            "absolute_riders": s.get("absolute_riders", 0),
            "delivered": len(s.get("delivered_orders", [])),
            "undelivered": len(s.get("undelivered_orders", [])),
            "episode_score": s.get("episode_score", 0.0),
            "accuracy": s.get("accuracy", 0.0),
            "radius_used": s.get("radius", 1.0),
            "city": s.get("city", "Indore"),
        }

    # ------------------------------------------------------------------
    # compute_action_from_state() — greedy, used by inference.py + app.py
    # ------------------------------------------------------------------

    def compute_action_from_state(self) -> dict:
        """Greedy dispatch: assign available riders to shops with pending orders."""
        s = self._state
        shops_data = []
        for sh in s["shops"]:
            pending = [oid for oid in sh.order_ids if oid in s["undelivered_orders"]]
            if pending:
                shops_data.append({
                    "id": sh.id,
                    "x": sh.position.x,
                    "y": sh.position.y,
                    "order_ids": pending,
                })
        riders_data = [
            {
                "id": r.id,
                "x": r.position.x,
                "y": r.position.y,
                "available": r.available,
            }
            for r in s["riders"]
        ]
        return assign_riders_to_shops(shops_data, riders_data)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_obs(self) -> DeliveryObservation:
        s = self._state
        return DeliveryObservation(
            orders=s["orders"],
            shops=s["shops"],
            riders=s["riders"],
            order_regions=s["order_regions"],
            shop_regions=s["shop_regions"],
            assignments=s["assignments"],
            delivered_orders=s["delivered_orders"],
            undelivered_orders=s["undelivered_orders"],
            current_drill=s["current_drill"],
            current_step=s["current_step"],
            difficulty=s["difficulty"],
            absolute_riders=s["absolute_riders"],
            episode_score=s["episode_score"],
            accuracy=s["accuracy"],
            city=s.get("city", "Indore"),
        )

    def _post_episode_learning(self) -> None:
        """LLM-driven adaptive difficulty adjustment. Never crashes."""
        s = self._state
        t = self.memory["difficulty_thresholds"]
        client = self._get_client()
        if client:
            try:
                prompt = (
                    f"Episode: difficulty={s['difficulty']}, orders={s['n_orders']}, "
                    f"riders={s['n_riders']}, absolute={s['absolute_riders']}, "
                    f"delivered={len(s['delivered_orders'])}/{s['n_orders']}, "
                    f"drills={s['current_drill']}, score={s['episode_score']:.3f}. "
                    f"Thresholds: easy>={t['easy_min_ratio']}, "
                    f"medium>={t['medium_min_ratio']}, hard>={t['hard_min_ratio']}. "
                    f"Should thresholds adjust? Score>0.85 in easy=too easy, adjust harder. "
                    f"Score<0.15=too hard, adjust easier. "
                    f'Respond ONLY JSON: {{"adjust":bool,"easy_min_ratio":float,'
                    f'"medium_min_ratio":float,"hard_min_ratio":float,"reasoning":"str"}}'
                )
                resp = client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=200,
                )
                text = (
                    resp.choices[0].message.content.strip()
                    .replace("```json", "").replace("```", "").strip()
                )
                data = json.loads(text)
                if data.get("adjust"):
                    self.memory["difficulty_thresholds"]["easy_min_ratio"] = float(
                        data["easy_min_ratio"]
                    )
                    self.memory["difficulty_thresholds"]["medium_min_ratio"] = float(
                        data["medium_min_ratio"]
                    )
                    self.memory["difficulty_thresholds"]["hard_min_ratio"] = float(
                        data["hard_min_ratio"]
                    )
            except Exception:
                pass  # Never crash on LLM failure

        ep = {
            "difficulty": s["difficulty"],
            "city": s.get("city", "Indore"),
            "n_orders": s["n_orders"],
            "n_riders": s["n_riders"],
            "absolute_riders": s["absolute_riders"],
            "delivered": len(s["delivered_orders"]),
            "drills": s["current_drill"],
            "score": s["episode_score"],
            "accuracy": s["accuracy"],
        }
        self.memory["episodes"].append(ep)
        self.memory["total_episodes"] += 1
        n = self.memory["total_episodes"]
        self.memory["avg_accuracy"] = (
            (self.memory["avg_accuracy"] * (n - 1)) + s["accuracy"]
        ) / n
        save_memory(self.memory)
