"""
AgentDeli — delivery_env/generator.py
Implements Order/Shop Region formation, conflict resolution, absolute rider
calculation, difficulty system, multi-drill simulation, and AI agent memory.

All coordinates passed in are km-space (x_km, y_km) from gps_to_km() in app.py.
The haversine-based distance is therefore approximated by Euclidean in km-space,
which is accurate enough for city-scale distances.
"""

import math
import random
import json
import os
import hashlib
from collections import defaultdict
from itertools import combinations
from typing import Optional

# ── Memory file paths (try Docker /app path, fall back to local) ─────────────
_MEM_PATH_DOCKER = "/app/agent_memory.json"
_MEM_PATH_LOCAL  = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "agent_memory.json")

def _mem_path():
    """Return the writable agent_memory.json path."""
    if os.path.isdir("/app"):
        return _MEM_PATH_DOCKER
    return os.path.normpath(_MEM_PATH_LOCAL)

# ── Default AGENT_MEMORY schema ───────────────────────────────────────────────
_DEFAULT_MEMORY = {
    "total_runs": 0,
    "difficulty_history": {
        "easy":       {"runs": [], "avg_score": 0.0, "threshold_pct": 1.0},
        "medium":     {"runs": [], "avg_score": 0.0, "threshold_range": [0.45, 0.99]},
        "hard":       {"runs": [], "avg_score": 0.0, "threshold_range": [0.20, 0.45]},
        "super_hard": {"runs": [], "avg_score": 0.0, "threshold_pct": 0.20},
    },
    "region_success_rate": 0.0,
    "last_10_scores": [],
    "strategy": "normal",
    "radius_tolerance": 1.0,
    "improvement_count": 0,
    "regression_count": 0,
    # Extended schema for AI learning (Section 7)
    "episodes": [],          # list of episode dicts for pattern learning
    "total_episodes": 0,
}

AGENT_MEMORY = dict(_DEFAULT_MEMORY)
# Deep-copy mutable sub-structures so defaults aren't shared
AGENT_MEMORY["difficulty_history"] = {
    k: dict(v) for k, v in _DEFAULT_MEMORY["difficulty_history"].items()
}
AGENT_MEMORY["last_10_scores"] = []
AGENT_MEMORY["episodes"] = []

try:
    with open(_mem_path(), "r") as _f:
        _loaded = json.load(_f)
        # Merge loaded data into AGENT_MEMORY, preserving new keys
        for _k, _v in _loaded.items():
            if _k == "difficulty_history" and isinstance(_v, dict):
                for _dk, _dv in _v.items():
                    if _dk in AGENT_MEMORY["difficulty_history"]:
                        AGENT_MEMORY["difficulty_history"][_dk].update(_dv)
                    else:
                        AGENT_MEMORY["difficulty_history"][_dk] = _dv
            else:
                AGENT_MEMORY[_k] = _v
except Exception:
    pass  # First run — use defaults

# ── Module-level state shared across absolute + drill phases ──────────────────
_shop_to_orders: dict = {}   # shop_idx → [order_idx, ...]
_raw_reward: float    = 0.0

# ── City data ─────────────────────────────────────────────────────────────────
CITY_DATA = {
    "Indore":    {"lat": 22.7196, "lon": 75.8577,
                  "lat_range": (22.60, 22.84), "lon_range": (75.72, 75.99)},
    "Mumbai":    {"lat": 19.0760, "lon": 72.8777,
                  "lat_range": (18.89, 19.27), "lon_range": (72.77, 72.99)},
    "Delhi":     {"lat": 28.6139, "lon": 77.2090,
                  "lat_range": (28.40, 28.88), "lon_range": (76.84, 77.35)},
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946,
                  "lat_range": (12.83, 13.14), "lon_range": (77.46, 77.75)},
    "Chennai":   {"lat": 13.0827, "lon": 80.2707,
                  "lat_range": (12.91, 13.23), "lon_range": (80.17, 80.33)},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867,
                  "lat_range": (17.25, 17.55), "lon_range": (78.35, 78.63)},
    "Kolkata":   {"lat": 22.5726, "lon": 88.3639,
                  "lat_range": (22.45, 22.70), "lon_range": (88.27, 88.47)},
}


# ═════════════════════════════════════════════════════════════════════════════
# BASIC UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def get_city_km_bounds(city: str) -> dict:
    """Return {"width": km, "height": km} for the given city bounding box."""
    try:
        dat = CITY_DATA.get(city, CITY_DATA["Indore"])
        lat_min, lat_max = dat["lat_range"]
        lon_min, lon_max = dat["lon_range"]
        lat_c = dat["lat"]
        h_km = (lat_max - lat_min) * 110.574
        w_km = (lon_max - lon_min) * 111.32 * math.cos(math.radians(lat_c))
        return {"width": w_km, "height": h_km}
    except Exception:
        return {"width": 30.0, "height": 25.0}


def generate_random_positions(n: int, city: str) -> list:
    """Return n random (lat, lon) positions within the city bounding box."""
    try:
        dat = CITY_DATA.get(city, CITY_DATA["Indore"])
        lo_lat, hi_lat = dat["lat_range"]
        lo_lon, hi_lon = dat["lon_range"]
        return [(random.uniform(lo_lat, hi_lat),
                 random.uniform(lo_lon, hi_lon)) for _ in range(n)]
    except Exception:
        dat = CITY_DATA["Indore"]
        return [(random.uniform(dat["lat_range"][0], dat["lat_range"][1]),
                 random.uniform(dat["lon_range"][0], dat["lon_range"][1]))
                for _ in range(n)]


def euclidean_km(p1: tuple, p2: tuple) -> float:
    """
    Straight-line distance between two km-space points (x_km, y_km).
    Inputs are already in km coordinates (via gps_to_km in app.py).
    """
    try:
        if p1 == p2:
            return 0.0
        d = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
        return max(d, 1e-9)
    except Exception:
        return 1e-9


def assign_shops_to_orders(n_orders: int, n_shops: int) -> dict:
    """
    Assign orders to shops such that every shop has at least 1 order.
    Returns dict: shop_idx → [order_idx, ...].
    """
    try:
        if n_shops <= 0:
            return {}
        if n_orders <= 0:
            return {i: [] for i in range(n_shops)}

        stoo = {i: [] for i in range(n_shops)}
        orders = list(range(n_orders))
        random.shuffle(orders)

        # Guarantee each shop gets at least 1 order (up to n_shops shops)
        for i in range(min(n_orders, n_shops)):
            stoo[i].append(orders[i])

        # Distribute remaining orders randomly
        for o in orders[min(n_orders, n_shops):]:
            stoo[random.randint(0, n_shops - 1)].append(o)

        return stoo
    except Exception:
        return {0: list(range(n_orders))}


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CIRCULAR REGION BUILDING
# ═════════════════════════════════════════════════════════════════════════════

def _circle_centers_through_two_points(p1: tuple, p2: tuple, r: float) -> list:
    """
    Compute the (up to 2) centers of circles of radius r that pass through
    both p1 and p2.  Returns a list of (cx, cy) tuples (0, 1, or 2 elements).
    Also returns the midpoint as a fallback.
    """
    centers = []
    try:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        d = math.sqrt(dx * dx + dy * dy)
        if d < 1e-12 or d > 2 * r + 1e-9:
            return [(  (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2  )]

        # midpoint
        mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
        h = math.sqrt(max(0.0, r * r - (d / 2) ** 2))

        # perpendicular unit vector
        px, py = -dy / d, dx / d

        centers.append((mx + h * px, my + h * py))
        centers.append((mx - h * px, my - h * py))
        centers.append((mx, my))          # also try midpoint
    except Exception:
        centers = [((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)]
    return centers


def build_circular_regions(points_xy: list, radius: float,
                           min_members: int = 2) -> list:
    """
    Build all maximal candidate regions for the given set of km-space points.

    Algorithm (Section 2, Step 1):
    • For every pair (i, j) within 2*radius distance, compute all circle
      centers of radius `radius` that pass through both i and j.
    • For each such center, collect every point within `radius` → one candidate.
    • Deduplicate by frozenset of member indices.

    Returns list of candidate dicts:
        {cx, cy, radius, members: [idx,...], pairwise_dist: float}

    The radius_tolerance from AGENT_MEMORY is applied as a small bias.
    """
    try:
        n = len(points_xy)
        if n < min_members:
            return []

        tol = float(AGENT_MEMORY.get("radius_tolerance", 1.0))
        r = radius * tol

        seen: set = set()
        candidates: list = []

        for i, j in combinations(range(n), 2):
            d_ij = euclidean_km(points_xy[i], points_xy[j])
            if d_ij > 2 * r + 1e-9:
                continue  # can never fit in a circle of radius r

            centers = _circle_centers_through_two_points(points_xy[i], points_xy[j], r)

            for cx, cy in centers:
                # Collect all points within radius r of this center
                members = [k for k in range(n)
                           if euclidean_km(points_xy[k], (cx, cy)) <= r + 1e-9]
                if len(members) < min_members:
                    continue

                mset = frozenset(members)
                if mset in seen:
                    continue
                seen.add(mset)

                # Centroid of the member points
                c_x = sum(points_xy[m][0] for m in members) / len(members)
                c_y = sum(points_xy[m][1] for m in members) / len(members)

                # Sum of pairwise distances (tightness measure)
                p_sum = sum(
                    euclidean_km(points_xy[m1], points_xy[m2])
                    for m1 in members for m2 in members if m1 < m2
                )

                candidates.append({
                    "cx": c_x,
                    "cy": c_y,
                    "radius": radius,   # store original (non-toleranced) radius
                    "members": sorted(members),
                    "pairwise_dist": p_sum,
                    "has_match": False,
                    "match_sr_dist": float("inf"),
                })

        return candidates
    except Exception:
        return []


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CONFLICT RESOLUTION (Step 2)
# ═════════════════════════════════════════════════════════════════════════════

def _score_candidate(cand: dict) -> tuple:
    """
    Return a sort key (lower = better) for a candidate region.
    Priority: has_match (Case A), –member_count, pairwise_dist.
    """
    return (
        0 if cand.get("has_match") else 1,
        cand.get("match_sr_dist", float("inf")),
        -len(cand["members"]),
        cand.get("pairwise_dist", 0.0),
    )


def select_regions(candidates: list, n_points: int,
                   memory_bonus: float = 0.0) -> tuple:
    """
    Select a non-overlapping set of regions from `candidates` (conflict resolver).

    Implements Section 2 priority rules:
      Priority 1: candidates annotated has_match=True first (saves most riders)
      Priority 2: match distance (smaller = better)
      Priority 3: most members (covers more = fewer solo riders)
      Priority 4: tightest cluster (smallest pairwise_dist)

    `memory_bonus`: extra score boost from past episode learning (Section 7).

    Returns (selected_regions, solo_point_indices).
    """
    try:
        if not candidates:
            return [], list(range(n_points))

        # Sort by composite key
        try:
            sorted_cands = sorted(candidates, key=_score_candidate)
        except Exception:
            sorted_cands = sorted(candidates,
                                  key=lambda c: -len(c["members"]))

        selected = []
        assigned: set = set()

        for cand in sorted_cands:
            m_set = set(cand["members"])
            if m_set & assigned:
                continue  # conflict — skip
            selected.append(cand)
            assigned.update(m_set)

        solo = [i for i in range(n_points) if i not in assigned]
        return selected, solo
    except Exception:
        return [], list(range(n_points))


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — MEMORY-BASED LEARNING BONUS
# ═════════════════════════════════════════════════════════════════════════════

def _layout_hash(points_xy: list) -> str:
    """Create a short hash of the point layout for memory matching."""
    try:
        key = "|".join(f"{x:.2f},{y:.2f}" for x, y in sorted(points_xy))
        return hashlib.md5(key.encode()).hexdigest()[:8]
    except Exception:
        return ""


def _memory_bonus_for_candidate(cand: dict, city: str, n_orders: int,
                                  n_riders: int) -> float:
    """
    Return a small reward bonus (0–0.1) if memory has a similar past episode
    where the same pattern led to a good outcome. (Section 7, step 3)
    """
    try:
        bonus = 0.0
        episodes = AGENT_MEMORY.get("episodes", [])
        for ep in episodes[-20:]:  # only recent 20
            if ep.get("city") != city:
                continue
            past_n = ep.get("n_orders", 0)
            past_r = ep.get("n_riders", 0)
            # Similar configuration: ±10%
            if (abs(past_n - n_orders) / max(n_orders, 1) > 0.10 or
                    abs(past_r - n_riders) / max(n_riders, 1) > 0.10):
                continue
            past_reward = ep.get("reward", 0.0)
            bonus = max(bonus, 0.1 * past_reward)
        return bonus
    except Exception:
        return 0.0


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — ABSOLUTE RIDERS CALCULATION
# ═════════════════════════════════════════════════════════════════════════════

def _count_connections(final_or: list, final_sr: list,
                        solo_orders: list, solo_shops: list,
                        shop_to_orders: dict,
                        order_to_or_idx: dict) -> int:
    """
    Count the minimum number of rider connections (= absolute riders).

    Rules (Section 3 & 4):
    • Shop region → order region  : 1 connection per unique OR destination
    • Shop region → solo order    : 1 connection per solo order
    • Solo shop   → order region  : 1 connection per unique OR destination
    • Solo shop   → solo order    : 1 connection per solo order
    • Same shop serves multiple orders in the same OR → still 1 connection
    """
    connections = 0

    # --- Shop regions ---
    for sr in final_sr:
        # All orders served by any shop in this shop region
        orders_served = []
        for s in sr["members"]:
            orders_served.extend(shop_to_orders.get(s, []))

        # Group by destination: OR index (>= 0) or solo (-1 per order)
        dest_or_indices: set = set()
        solo_count = 0
        for o in orders_served:
            or_idx = order_to_or_idx.get(o, -1)
            if or_idx >= 0:
                dest_or_indices.add(or_idx)
            else:
                solo_count += 1  # each solo order needs its own rider

        connections += len(dest_or_indices) + solo_count

    # --- Solo shops ---
    for s in solo_shops:
        orders_served = shop_to_orders.get(s, [])

        # Same consolidation: per OR destination 1 connection; per solo 1 each
        dest_or_indices: set = set()
        solo_count = 0
        for o in orders_served:
            or_idx = order_to_or_idx.get(o, -1)
            if or_idx >= 0:
                dest_or_indices.add(or_idx)
            else:
                solo_count += 1

        connections += len(dest_or_indices) + solo_count

    return max(connections, 1)


def compute_absolute_riders(orders_xy: list, shops_xy: list,
                             radius: float = 1.0) -> tuple:
    """
    Compute the absolute minimum riders needed (Section 4).

    Uses radius=1.0 km regardless of difficulty level.
    Returns: (abs_riders, final_or_regions, final_sr_regions,
               solo_orders, solo_shops)
    """
    try:
        global _shop_to_orders

        if not orders_xy or not shops_xy:
            return 1, [], [], list(range(len(orders_xy))), list(range(len(shops_xy)))

        ABS_RADIUS = 1.0  # always 1.0 for absolute riders (Section 4)

        # ── Shop assignment ───────────────────────────────────────────────────
        _shop_to_orders = assign_shops_to_orders(len(orders_xy), len(shops_xy))
        order_to_shop = {}
        for s, ords in _shop_to_orders.items():
            for o in ords:
                order_to_shop[o] = s

        # ── Build all candidate regions ───────────────────────────────────────
        or_cands = build_circular_regions(orders_xy, ABS_RADIUS)
        sr_cands = build_circular_regions(shops_xy, ABS_RADIUS)

        # ── Annotate OR candidates with shop-region match info ────────────────
        for cand in or_cands:
            shops_serving = set(order_to_shop.get(o, -1) for o in cand["members"])
            shops_serving.discard(-1)
            for sr in sr_cands:
                if set(sr["members"]) & shops_serving:
                    cand["has_match"] = True
                    d = euclidean_km((sr["cx"], sr["cy"]), (cand["cx"], cand["cy"]))
                    if d < cand["match_sr_dist"]:
                        cand["match_sr_dist"] = d

        # ── Select non-overlapping order regions ──────────────────────────────
        final_or, solo_orders = select_regions(or_cands, len(orders_xy))
        order_to_or_idx = {o: i for i, reg in enumerate(final_or)
                           for o in reg["members"]}

        # ── Select non-overlapping shop regions ───────────────────────────────
        # Annotate SR candidates: valid only if ALL their orders go to at most
        # one OR destination (else they'd split a delivery and cost more riders)
        for cand in sr_cands:
            orders_served = []
            for s in cand["members"]:
                orders_served.extend(_shop_to_orders.get(s, []))
            or_dest = set(order_to_or_idx.get(o, -1) for o in orders_served)
            or_dest.discard(-1)
            # Allow shop regions even if they serve multiple OR destinations;
            # conflict resolution will handle it. Just annotate.
            cand["has_match"] = len(or_dest) > 0
            if or_dest:
                # pick distance to best-matching OR centroid
                best_d = float("inf")
                for or_idx in or_dest:
                    d = euclidean_km(
                        (cand["cx"], cand["cy"]),
                        (final_or[or_idx]["cx"], final_or[or_idx]["cy"])
                    )
                    if d < best_d:
                        best_d = d
                cand["match_sr_dist"] = best_d

        final_sr, solo_shops = select_regions(sr_cands, len(shops_xy))

        # ── Count connections = absolute riders ───────────────────────────────
        abs_riders = _count_connections(
            final_or, final_sr, solo_orders, solo_shops,
            _shop_to_orders, order_to_or_idx
        )

        return abs_riders, final_or, final_sr, solo_orders, solo_shops

    except Exception:
        n_o = len(orders_xy) if orders_xy else 0
        n_s = len(shops_xy) if shops_xy else 0
        return 1, [], [], list(range(n_o)), list(range(n_s))


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — DIFFICULTY CLASSIFICATION
# ═════════════════════════════════════════════════════════════════════════════

def decide_difficulty(n_riders: int, abs_riders: int) -> tuple:
    """
    Return (difficulty_name, radius_km) based on rider ratio.

    EASY:       ratio >= 1.0   → 1.0 km
    MEDIUM:     0.45 <= ratio < 1.0 → 1.5 km
    HARD:       0.20 <= ratio < 0.45 → 2.0 km
    SUPER HARD: ratio < 0.20   → 2.5 km
    """
    try:
        ratio = n_riders / max(abs_riders, 1)
        if ratio >= 1.0:
            return "easy", 1.0
        elif ratio >= 0.45:
            return "medium", 1.5
        elif ratio >= 0.20:
            return "hard", 2.0
        else:
            return "super_hard", 2.5
    except Exception:
        return "easy", 1.0


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 + 5 — DRILL DELIVERY SIMULATION
# ═════════════════════════════════════════════════════════════════════════════

def run_delivery_drill(orders_xy: list, shops_xy: list, riders_xy: list,
                       radius: float, context: dict) -> tuple:
    """
    Execute one delivery drill.

    context must contain:
        "shop_to_orders": dict {shop_idx: [order_idx, ...]}
        "drill_num":      int

    Returns: (delivered, undelivered, rider_asgn, idle_riders,
               or_regions, sr_regions)
    """
    try:
        global _shop_to_orders, _raw_reward

        # ── Resolve shop_to_orders ────────────────────────────────────────────
        shop_to_orders = context.get("shop_to_orders")
        if not shop_to_orders:
            if _shop_to_orders:
                shop_to_orders = _shop_to_orders
            else:
                shop_to_orders = assign_shops_to_orders(
                    len(orders_xy), len(shops_xy))

        order_to_shop = {}
        for s, ords in shop_to_orders.items():
            for o in ords:
                order_to_shop[o] = s

        # ── Build regions for this drill radius ───────────────────────────────
        or_cands = build_circular_regions(orders_xy, radius)
        sr_cands = build_circular_regions(shops_xy, radius)

        # Annotate OR candidates
        for cand in or_cands:
            shops_serving = set(order_to_shop.get(o, -1)
                                for o in cand["members"])
            shops_serving.discard(-1)
            for sr in sr_cands:
                if set(sr["members"]) & shops_serving:
                    cand["has_match"] = True
                    d = euclidean_km((sr["cx"], sr["cy"]),
                                     (cand["cx"], cand["cy"]))
                    if d < cand["match_sr_dist"]:
                        cand["match_sr_dist"] = d

        or_regions, solo_orders = select_regions(or_cands, len(orders_xy))
        order_to_or_idx = {o: i for i, reg in enumerate(or_regions)
                           for o in reg["members"]}

        # Annotate SR candidates
        for cand in sr_cands:
            orders_served = []
            for s in cand["members"]:
                orders_served.extend(shop_to_orders.get(s, []))
            or_dest = set(order_to_or_idx.get(o, -1) for o in orders_served)
            or_dest.discard(-1)
            cand["has_match"] = len(or_dest) > 0
            if or_dest:
                best_d = float("inf")
                for or_idx in or_dest:
                    d = euclidean_km(
                        (cand["cx"], cand["cy"]),
                        (or_regions[or_idx]["cx"], or_regions[or_idx]["cy"])
                    )
                    if d < best_d:
                        best_d = d
                cand["match_sr_dist"] = best_d

        sr_regions, solo_shops = select_regions(sr_cands, len(shops_xy))

        # ── Build delivery units (shop-region or solo-shop) ───────────────────
        # Each unit encapsulates a position + list of shops + list of orders
        units = []

        for sr in sr_regions:
            orders_served = []
            for s in sr["members"]:
                orders_served.extend(shop_to_orders.get(s, []))
            units.append({
                "pos": (sr["cx"], sr["cy"]),
                "shops": sr["members"],
                "orders": orders_served,
            })

        for s in solo_shops:
            units.append({
                "pos": shops_xy[s],
                "shops": [s],
                "orders": shop_to_orders.get(s, []),
            })

        # ── Assign riders to units (Gale-Shapley-style matching) ──────────────
        unassigned_units = list(units)
        unassigned_riders = list(range(len(riders_xy)))
        rider_asgn: dict = {}

        while unassigned_units and unassigned_riders:
            # Build preference lists for each unit
            prefs = {}
            for u_idx, unit in enumerate(unassigned_units):
                prefs[u_idx] = sorted(
                    unassigned_riders,
                    key=lambda r: euclidean_km(unit["pos"], riders_xy[r])
                )

            # Tentative assignments: each unit proposes to its top rider
            claimed = defaultdict(list)
            for u_idx in range(len(unassigned_units)):
                if prefs[u_idx]:
                    claimed[prefs[u_idx][0]].append(u_idx)

            assigned_this_round: set = set()
            for rider, wanting in claimed.items():
                if not wanting:
                    continue
                if len(wanting) == 1:
                    winner = wanting[0]
                else:
                    # Tie-break: prefer unit whose 2nd choice is farthest away
                    def _worst_alt(u_idx):
                        p = prefs[u_idx]
                        if len(p) >= 2:
                            return euclidean_km(
                                unassigned_units[u_idx]["pos"],
                                riders_xy[p[1]]
                            )
                        return float("inf")
                    winner = max(wanting, key=_worst_alt)

                u = unassigned_units[winner]
                rider_asgn[rider] = {
                    "shops":  u["shops"],
                    "orders": u["orders"],
                }
                assigned_this_round.add(winner)
                unassigned_riders.remove(rider)

            # Remove assigned units (in reverse order to preserve indices)
            for u_idx in sorted(assigned_this_round, reverse=True):
                unassigned_units.pop(u_idx)

        # ── Compute results ───────────────────────────────────────────────────
        delivered_set: set = set()
        for info in rider_asgn.values():
            delivered_set.update(info["orders"])

        delivered    = sorted(delivered_set)
        undelivered  = [o for o in range(len(orders_xy)) if o not in delivered_set]
        idle_riders  = [r for r in range(len(riders_xy)) if r not in rider_asgn]

        # Update module-level reward tracker
        _raw_reward += len(delivered) * 1.0
        _raw_reward -= len(undelivered) * 0.5
        _raw_reward -= len(idle_riders) * 0.2

        return delivered, undelivered, rider_asgn, idle_riders, or_regions, sr_regions

    except Exception:
        return ([], list(range(len(orders_xy))),
                {}, list(range(len(riders_xy))), [], [])


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — AGENT MEMORY UPDATE (WITH REWARD SIGNAL)
# ═════════════════════════════════════════════════════════════════════════════

def update_agent_memory(difficulty: str, score: float,
                         extra: Optional[dict] = None) -> None:
    """
    Store episode result in AGENT_MEMORY and persist to disk.

    `extra` can carry: city, n_orders, n_shops, n_riders, abs_riders,
                       delivered, drills, total_dist, reward.
    """
    try:
        AGENT_MEMORY["total_runs"] = AGENT_MEMORY.get("total_runs", 0) + 1
        AGENT_MEMORY["total_episodes"] = AGENT_MEMORY.get("total_episodes", 0) + 1

        scores = AGENT_MEMORY.setdefault("last_10_scores", [])
        scores.append(score)
        if len(scores) > 10:
            scores.pop(0)

        dh = AGENT_MEMORY["difficulty_history"].get(difficulty)
        if dh:
            dh.setdefault("runs", []).append(score)
            if len(dh["runs"]) > 20:
                dh["runs"].pop(0)
            dh["avg_score"] = sum(dh["runs"]) / max(1, len(dh["runs"]))

            if len(dh["runs"]) >= 5:
                avg = dh["avg_score"]
                if difficulty == "easy":
                    t = dh.get("threshold_pct", 1.0)
                    if avg > 0.88:
                        dh["threshold_pct"] = min(1.5, t + 0.05)
                    elif avg < 0.60:
                        dh["threshold_pct"] = max(0.8, t - 0.05)
                elif difficulty == "medium":
                    rng = dh.get("threshold_range", [0.45, 0.99])
                    if avg > 0.85:
                        dh["threshold_range"][0] = min(rng[0] + 0.03, 0.70)
                    elif avg < 0.50:
                        dh["threshold_range"][0] = max(rng[0] - 0.03, 0.10)

        # Track improvement/regression
        if len(scores) >= 2:
            prev_avg = sum(scores[:-1]) / (len(scores) - 1)
            if score > prev_avg:
                AGENT_MEMORY["improvement_count"] = \
                    AGENT_MEMORY.get("improvement_count", 0) + 1
            else:
                AGENT_MEMORY["regression_count"] = \
                    AGENT_MEMORY.get("regression_count", 0) + 1

        # Adapt radius tolerance based on region_success_rate
        rsr = AGENT_MEMORY.get("region_success_rate", 0.0)
        if rsr < 0.5:
            AGENT_MEMORY["strategy"] = "conservative"
            AGENT_MEMORY["radius_tolerance"] = 0.9
        elif rsr > 0.85:
            AGENT_MEMORY["strategy"] = "aggressive"
            AGENT_MEMORY["radius_tolerance"] = 1.1
        else:
            AGENT_MEMORY["strategy"] = "normal"
            AGENT_MEMORY["radius_tolerance"] = 1.0

        # Store episode record for learning (Section 7)
        if extra:
            ep = {
                "difficulty":       difficulty,
                "city":             extra.get("city", ""),
                "n_orders":         extra.get("n_orders", 0),
                "n_shops":          extra.get("n_shops", 0),
                "n_riders":         extra.get("n_riders", 0),
                "absolute_riders":  extra.get("abs_riders", 0),
                "delivered":        extra.get("delivered", 0),
                "drills":           extra.get("drills", 1),
                "score":            score,
                "accuracy":         extra.get("accuracy", 0.0),
                "reward":           extra.get("reward", 0.0),
                "total_dist":       extra.get("total_dist", 0.0),
            }
            eps = AGENT_MEMORY.setdefault("episodes", [])
            eps.append(ep)
            if len(eps) > 100:
                eps.pop(0)

        # Persist
        try:
            with open(_mem_path(), "w") as f:
                json.dump(AGENT_MEMORY, f, indent=2)
        except Exception:
            pass  # read-only filesystem on HF — silently skip

    except Exception:
        pass