"""
DeliveryEnv — OpenEnv-compliant last-mile delivery routing environment.
Implements full OpenEnv interface: reset(), step(), state()
"""
import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    DeliveryObservation,
    DeliveryAction,
    StepReward,
    OrderEntity,
    ShopEntity,
    RiderEntity,
    Region,
    Position,
)
from .generator import (
    build_circular_regions,
    compute_absolute_riders,
    assign_riders_to_shops,
)


class DeliveryEnv:
    """OpenEnv-compliant last-mile delivery routing environment."""

    MEMORY_FILE = "agent_memory.json"

    def __init__(self):
        self.memory = self._load_memory()
        self._state: Dict[str, Any] = {}
        self._api_key = os.environ.get("OPENAI_API_KEY", "dummy")
        self._base_url = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
        self.model_name = os.environ.get("MODEL_NAME", "gpt-4o-mini")
        self.client = None  # Created lazily on first use

    def _get_client(self):
        if self.client is None:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url
            )
        return self.client

    # ------------------------------------------------------------------ #
    # Memory helpers
    # ------------------------------------------------------------------ #

    def _load_memory(self) -> Dict:
        if os.path.exists(self.MEMORY_FILE):
            try:
                with open(self.MEMORY_FILE) as f:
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

    def _save_memory(self) -> None:
        try:
            with open(self.MEMORY_FILE, "w") as f:
                json.dump(self.memory, f, indent=2)
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Difficulty helpers
    # ------------------------------------------------------------------ #

    def _select_difficulty(self, n_riders: int, absolute_riders: int) -> str:
        t = self.memory["difficulty_thresholds"]
        ratio = n_riders / max(absolute_riders, 1)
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

    # ------------------------------------------------------------------ #
    # reset()
    # ------------------------------------------------------------------ #

    def reset(
        self,
        task: str = "easy",
        n_orders: int = None,
        n_shops: int = None,
        n_riders: int = None,
        seed_positions: dict = None,
    ) -> DeliveryObservation:
        """
        Reset the environment.

        Parameters
        ----------
        task          : one of easy / medium / hard / super_hard
                        (used for inference.py task-based runs)
        n_orders      : user-provided order count
        n_shops       : user-provided shop count
        n_riders      : user-provided rider count
        seed_positions: pre-set positions dict (used when user confirms a map):
                        {"orders": [(x,y)...], "shops": [(x,y)...], "riders": [(x,y)...]}
        """
        task_defaults = {"easy": 5, "medium": 10, "hard": 10, "super_hard": 15}
        n = task_defaults.get(task, 10)

        if n_orders is None:
            n_orders = n
        if n_shops is None:
            n_shops = min(n, n_orders)
        if n_riders is None:
            abs_r = max(1, n_orders // 2)
            if task == "easy":
                n_riders = abs_r + 2
            elif task == "medium":
                n_riders = max(1, int(abs_r * 0.6))
            elif task == "hard":
                n_riders = max(1, int(abs_r * 0.35))
            else:
                n_riders = max(1, int(abs_r * 0.15))

        # Enforce: shops cannot exceed orders
        n_shops = min(n_shops, n_orders)

        # ---- Generate positions ----
        if seed_positions:
            orders_pos = list(seed_positions["orders"])
            shops_pos = list(seed_positions["shops"])
            riders_pos = list(seed_positions["riders"])
        else:
            orders_pos = [
                (random.uniform(0.5, 9.5), random.uniform(0.5, 9.5))
                for _ in range(n_orders)
            ]
            shops_pos = [
                (random.uniform(0.5, 9.5), random.uniform(0.5, 9.5))
                for _ in range(n_shops)
            ]
            riders_pos = [
                (random.uniform(0.5, 9.5), random.uniform(0.5, 9.5))
                for _ in range(n_riders)
            ]

        # ---- Assign shops to orders (every shop gets ≥1 order) ----
        shop_order_map: Dict[int, List[int]] = {i: [] for i in range(n_shops)}
        order_shop_map: Dict[int, int] = {}

        # First pass: guarantee each shop has at least one order
        shop_indices = list(range(n_shops))
        random.shuffle(shop_indices)
        for rank, shop_idx in enumerate(shop_indices):
            order_idx = rank % n_orders
            shop_order_map[shop_idx].append(order_idx)
            order_shop_map[order_idx] = shop_idx

        # Second pass: assign any uncovered orders
        for order_idx in range(n_orders):
            if order_idx not in order_shop_map:
                shop_idx = random.randint(0, n_shops - 1)
                shop_order_map[shop_idx].append(order_idx)
                order_shop_map[order_idx] = shop_idx

        # ---- Build entity objects ----
        orders: List[OrderEntity] = [
            OrderEntity(
                id=f"order_{i}",
                position=Position(x=orders_pos[i][0], y=orders_pos[i][1]),
                shop_id=f"shop_{order_shop_map.get(i, 0)}",
            )
            for i in range(n_orders)
        ]
        shops: List[ShopEntity] = [
            ShopEntity(
                id=f"shop_{i}",
                position=Position(x=shops_pos[i][0], y=shops_pos[i][1]),
                order_ids=[f"order_{j}" for j in shop_order_map[i]],
            )
            for i in range(n_shops)
        ]
        riders: List[RiderEntity] = [
            RiderEntity(
                id=f"rider_{i}",
                position=Position(x=riders_pos[i][0], y=riders_pos[i][1]),
                available=True,
            )
            for i in range(n_riders)
        ]

        # ---- Compute absolute riders (always radius=1.0, hidden) ----
        abs_riders = compute_absolute_riders(
            [(o.position.x, o.position.y) for o in orders],
            [(s.position.x, s.position.y) for s in shops],
            radius=1.0,
        )

        # ---- Select difficulty ----
        # For interactive runs use adaptive selection;
        # for task-based (inference.py) use the supplied task name directly.
        if seed_positions is not None or (
            n_orders is not None and n_shops is not None and n_riders is not None
            and seed_positions is None
            and task == "easy"
        ):
            difficulty = self._select_difficulty(n_riders, abs_riders)
        else:
            difficulty = task

        radius = self._get_radius(difficulty)

        # ---- Build regions ----
        order_region_data = build_circular_regions(
            [{"id": o.id, "x": o.position.x, "y": o.position.y} for o in orders],
            radius,
        )
        shop_region_data = build_circular_regions(
            [{"id": s.id, "x": s.position.x, "y": s.position.y} for s in shops],
            radius,
        )

        order_regions = [
            Region(
                id=r["id"],
                center=Position(x=r["cx"], y=r["cy"]),
                radius=r["radius"],
                member_ids=r["members"],
                total_internal_distance=r["internal_dist"],
            )
            for r in order_region_data
        ]
        shop_regions = [
            Region(
                id=r["id"],
                center=Position(x=r["cx"], y=r["cy"]),
                radius=r["radius"],
                member_ids=r["members"],
                total_internal_distance=r["internal_dist"],
            )
            for r in shop_region_data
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
        }

        return self._build_obs()

    # ------------------------------------------------------------------ #
    # step()
    # ------------------------------------------------------------------ #

    def step(
        self, action: DeliveryAction
    ) -> Tuple[DeliveryObservation, StepReward, bool, dict]:
        """Execute one delivery step (one drill)."""
        s = self._state
        s["current_step"] += 1

        assignments = action.assignments  # rider_id -> {shop_id, order_ids}
        s["assignments"] = assignments

        # ---- Process deliveries ----
        newly_delivered: List[str] = []
        riders_used = 0
        riders_idle = 0

        for rider_id, assignment in assignments.items():
            shop_id = assignment.get("shop_id")
            order_ids = assignment.get("order_ids", [])
            if shop_id and order_ids:
                riders_used += 1
                for oid in order_ids:
                    if oid in s["undelivered_orders"]:
                        newly_delivered.append(oid)
                        s["undelivered_orders"].remove(oid)
                        s["delivered_orders"].append(oid)
            else:
                if s["undelivered_orders"]:
                    riders_idle += 1

        all_done = len(s["undelivered_orders"]) == 0

        # ---- Compute step reward ----
        reward_breakdown: Dict[str, float] = {
            "delivery_reward": len(newly_delivered) * 0.30,
            "efficiency_bonus": riders_used * 0.10,
            "idle_penalty": -riders_idle * 0.10,
            "undelivered_penalty": -len(s["undelivered_orders"]) * 0.20,
        }

        if all_done:
            if s["current_drill"] == 1:
                reward_breakdown["single_drill_bonus"] = 0.20
            reward_breakdown["extra_drill_penalty"] = -(s["current_drill"] - 1) * 0.05

        step_reward_value = sum(reward_breakdown.values())
        step_reward_value = max(-1.0, min(1.0, step_reward_value))
        s["step_rewards"].append(step_reward_value)

        n_total = len(s["orders"])
        n_delivered = len(s["delivered_orders"])
        riders_saved = s["n_riders"] - riders_used

        # ---- Episode score ----
        episode_score = 0.0
        if all_done or not s["undelivered_orders"] or s["current_drill"] >= 10:
            episode_score = (
                (n_delivered / max(n_total, 1)) * 0.6
                + (max(0, riders_saved) / max(s["n_riders"], 1)) * 0.2
                + (1.0 / max(s["current_drill"], 1)) * 0.2
            )
            episode_score = min(1.0, max(0.0, episode_score))

        accuracy = (n_delivered / max(n_total, 1)) * 100.0
        s["episode_score"] = episode_score
        s["accuracy"] = accuracy

        # ---- If not done and progress made, prepare next drill ----
        if not all_done and newly_delivered:
            s["current_drill"] += 1
            # Delivered order positions become new rider starting points
            new_riders: List[RiderEntity] = []
            for oid in newly_delivered:
                for o in s["orders"]:
                    if o.id == oid:
                        new_riders.append(
                            RiderEntity(
                                id=f"rider_d{s['current_drill']}_{oid}",
                                position=o.position,
                                available=True,
                            )
                        )
            # Keep only riders not yet assigned in the final assignments dict
            used_rider_ids = set(assignments.keys())
            existing_riders = [r for r in s["riders"] if r.id not in used_rider_ids]
            s["riders"] = new_riders + existing_riders

            # Rebuild regions for remaining orders
            remaining_ids = set(s["undelivered_orders"])
            remaining_orders = [o for o in s["orders"] if o.id in remaining_ids]
            ord_data = build_circular_regions(
                [{"id": o.id, "x": o.position.x, "y": o.position.y} for o in remaining_orders],
                s["radius"],
            )
            s["order_regions"] = [
                Region(
                    id=r["id"],
                    center=Position(x=r["cx"], y=r["cy"]),
                    radius=r["radius"],
                    member_ids=r["members"],
                    total_internal_distance=r["internal_dist"],
                )
                for r in ord_data
            ]

        done = all_done or (not newly_delivered) or s["current_drill"] > 10

        if done:
            self._post_episode_learning()

        reward = StepReward(
            value=step_reward_value,
            breakdown=reward_breakdown,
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

    # ------------------------------------------------------------------ #
    # state()
    # ------------------------------------------------------------------ #

    def state(self) -> dict:
        """Return current state summary as a plain dict."""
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
        }

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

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
        )

    def _post_episode_learning(self) -> None:
        """Call LLM to potentially adjust difficulty thresholds. Never crashes."""
        s = self._state
        t = self.memory["difficulty_thresholds"]

        prompt = (
            f"Episode summary: difficulty={s['difficulty']}, "
            f"orders={s['n_orders']}, shops={s['n_shops']}, "
            f"riders_input={s['n_riders']}, absolute_riders={s['absolute_riders']}, "
            f"orders_delivered={len(s['delivered_orders'])}/{s['n_orders']}, "
            f"drills={s['current_drill']}, score={s['episode_score']:.3f}. "
            f"Current thresholds: easy>={t['easy_min_ratio']}, "
            f"medium>={t['medium_min_ratio']}, hard>={t['hard_min_ratio']}. "
            f"Should difficulty thresholds be adjusted? "
            f'Respond ONLY in JSON: {{"adjust": true/false, '
            f'"easy_min_ratio": float, "medium_min_ratio": float, '
            f'"hard_min_ratio": float, "reasoning": "string"}}'
        )

        try:
            response = self._get_client().chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
            )
            text = response.choices[0].message.content.strip()
            text = text.replace("```json", "").replace("```", "").strip()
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

        ep_data = {
            "difficulty": s["difficulty"],
            "n_orders": s["n_orders"],
            "n_riders": s["n_riders"],
            "absolute_riders": s["absolute_riders"],
            "delivered": len(s["delivered_orders"]),
            "drills": s["current_drill"],
            "score": s["episode_score"],
            "accuracy": s["accuracy"],
        }
        self.memory["episodes"].append(ep_data)
        self.memory["total_episodes"] += 1
        total = self.memory["total_episodes"]
        prev_avg = self.memory["avg_accuracy"]
        self.memory["avg_accuracy"] = (
            prev_avg * (total - 1) + s["accuracy"]
        ) / total
        self._save_memory()
