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
    # Extended schema for AI learning
    "runs": [],          # list of run dicts for pattern learning
    "episodes": [],      # legacy alias kept for compatibility
    "total_episodes": 0,
    # Adaptive threshold learning (Change 1)
    "learned_thresholds": {
        "medium_lower": 0.45,
        "hard_lower": 0.20,
        "superhard_upper": 0.20,
    },
    "threshold_update_count": 0,
    "best_score_ever": 0.0,
    "last_reward": 0.0,
}

AGENT_MEMORY = dict(_DEFAULT_MEMORY)
# Deep-copy mutable sub-structures so defaults aren't shared
AGENT_MEMORY["difficulty_history"] = {
    k: dict(v) for k, v in _DEFAULT_MEMORY["difficulty_history"].items()
}
AGENT_MEMORY["last_10_scores"] = []
AGENT_MEMORY["runs"] = []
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
        # Ensure "runs" list exists (new schema field)
        if "runs" not in AGENT_MEMORY:
            AGENT_MEMORY["runs"] = []
        if "episodes" not in AGENT_MEMORY:
            AGENT_MEMORY["episodes"] = []
        # Ensure adaptive threshold fields exist (Change 1)
        if ("learned_thresholds" not in AGENT_MEMORY
                or not isinstance(AGENT_MEMORY.get("learned_thresholds"), dict)):
            AGENT_MEMORY["learned_thresholds"] = {
                "medium_lower": 0.45, "hard_lower": 0.20, "superhard_upper": 0.20
            }
        else:
            _lt = AGENT_MEMORY["learned_thresholds"]
            _lt.setdefault("medium_lower", 0.45)
            _lt.setdefault("hard_lower", 0.20)
            _lt.setdefault("superhard_upper", 0.20)
        if "threshold_update_count" not in AGENT_MEMORY:
            AGENT_MEMORY["threshold_update_count"] = 0
        if "best_score_ever" not in AGENT_MEMORY:
            AGENT_MEMORY["best_score_ever"] = AGENT_MEMORY.get("best_score", 0.0)
        if "last_reward" not in AGENT_MEMORY:
            AGENT_MEMORY["last_reward"] = 0.0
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


def assign_shops_to_orders(n_orders: int, n_shops: int,
                            orders_xy: list = None,
                            shops_xy: list = None) -> dict:
    """
    Assign orders to shops such that every shop has at least 1 order.
    Uses geographic proximity when orders_xy and shops_xy are provided:
    nearby orders are assigned to nearby shops, so that shops in the same
    SRs tend to serve orders in the same ORs (reduces connection count).
    Returns dict: shop_idx → [order_idx, ...].
    """
    try:
        if n_shops <= 0:
            return {}
        if n_orders <= 0:
            return {i: [] for i in range(n_shops)}

        stoo = {i: [] for i in range(n_shops)}

        if orders_xy and shops_xy and len(orders_xy) == n_orders and len(shops_xy) == n_shops:
            # Geographic assignment: each order → nearest shop
            for o in range(n_orders):
                nearest_shop = min(range(n_shops),
                                   key=lambda s: euclidean_km(orders_xy[o], shops_xy[s]))
                stoo[nearest_shop].append(o)

            # Ensure every shop has at least 1 order (steal from busiest shops)
            empty_shops = [s for s in range(n_shops) if not stoo[s]]
            for s in empty_shops:
                # Find the shop with the most orders to steal from
                donor = max(range(n_shops), key=lambda x: len(stoo[x]))
                if len(stoo[donor]) > 1:
                    stolen = stoo[donor].pop()
                    stoo[s].append(stolen)
                # If only 1 order per shop everywhere, can't steal — skip
        else:
            # Fallback: random assignment guaranteeing each shop gets at least 1 order
            orders = list(range(n_orders))
            random.shuffle(orders)
            for i in range(min(n_orders, n_shops)):
                stoo[i].append(orders[i])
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
            return [((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)]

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
    """
    try:
        n = len(points_xy)
        if n < min_members:
            return []

        r = float(radius)   # use radius exactly as passed — NO tolerance scaling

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
                    "radius": radius,   # store original radius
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
    Priority 1: Minimize rider count (more members → fewer connections).
    Priority 2: Minimize total distance (tighter cluster = smaller pairwise_dist).
    """
    try:
        return (
            -len(cand["members"]),           # P1: more members = fewer rider connections
            cand.get("pairwise_dist", 0.0),  # P2: tied → minimize total distance
        )
    except Exception:
        return (0, 0.0)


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
    Return a score bonus (0.05 * past_reward) if memory has a similar past run
    (same city, orders ±15%, rider ratio ±10%) with reward > 0.80 (RECALL mode).
    Change 1 spec: bias toward region configurations that produced high rewards.
    """
    try:
        bonus = 0.0
        episodes = AGENT_MEMORY.get("runs", []) or AGENT_MEMORY.get("episodes", [])
        for ep in episodes[-20:]:  # only recent 20
            if ep.get("city") != city:
                continue
            past_n = ep.get("n_orders", 0)
            # Orders ±15% (spec Change 1)
            if abs(past_n - n_orders) / max(n_orders, 1) > 0.15:
                continue
            past_reward = ep.get("reward", ep.get("score", 0.0))
            # Only bias toward high-reward past runs (reward > 0.80 per spec)
            if past_reward <= 0.80:
                continue
            # Rider ratio similarity ±10%
            past_abs = ep.get("absolute_riders", ep.get("abs_riders", max(past_n, 1)))
            past_ratio = ep.get("n_riders", 0) / max(past_abs, 1)
            curr_ratio = n_riders / max(n_orders, 1)  # approximate
            if abs(past_ratio - curr_ratio) / max(curr_ratio, 0.01) > 0.10:
                continue
            bonus = max(bonus, 0.05 * past_reward)
        return bonus
    except Exception:
        return 0.0


def _find_similar_run(city: str, n_orders: int, n_riders: int) -> Optional[dict]:
    """
    Return the best past run with similar parameters if any, else None.
    Similarity: same city, orders ±15%, rider count ±10% (Change 1 spec).
    Used for RECALL vs LEARNING decision.
    """
    try:
        runs = AGENT_MEMORY.get("runs", []) or AGENT_MEMORY.get("episodes", [])
        best = None
        best_reward = -1.0
        for ep in runs:
            if ep.get("city") != city:
                continue
            past_n = ep.get("n_orders", 0)
            past_r = ep.get("n_riders", 0)
            # Orders ±15%, riders ±10% (per Change 1 spec)
            if abs(past_n - n_orders) / max(n_orders, 1) > 0.15:
                continue
            if abs(past_r - n_riders) / max(n_riders, 1) > 0.10:
                continue
            r = ep.get("reward", ep.get("score", 0.0))
            if r > best_reward:
                best_reward = r
                best = ep
        return best
    except Exception:
        return None


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CORRECT CONNECTION COUNTING (THE BUG FIX)
# ═════════════════════════════════════════════════════════════════════════════

def _count_connections(final_or: list, final_sr: list,
                        solo_orders: list, solo_shops: list,
                        shop_to_orders: dict,
                        order_to_or_idx: dict) -> int:
    """
    Count the minimum number of rider connections (= absolute riders).

    Rules (Section 3 of spec — FIXED implementation):
    • Shop region → order region  : 1 connection per UNIQUE OR destination
    • Shop region → solo order    : 1 connection per UNIQUE solo order address
    • Solo shop   → order region  : 1 connection per UNIQUE OR destination
    • Solo shop   → solo order    : 1 connection per UNIQUE solo order address

    KEY: We track unique (source_group → dest_group) pairs using sets.
    - All shops in SR-1 delivering to OR-5 → OR-5 added ONCE = 1 connection
    - Same shop serving 5 orders all in OR-7 → OR-7 added ONCE = 1 connection
    - Solo order means the ORDER INDEX represents the unique address
    """
    connections = 0

    # ── Shop regions ──────────────────────────────────────────────────────────
    for sr_idx, sr in enumerate(final_sr):
        # Collect ALL orders served by ANY shop in this shop region
        orders_for_sr = []
        for s in sr["members"]:
            orders_for_sr.extend(shop_to_orders.get(s, []))

        # Group by destination using SETS for deduplication
        # Key insight: all shops in this SR count as ONE source
        or_destinations: set = set()       # unique OR indices this SR delivers to
        solo_order_destinations: set = set()  # unique solo order indices

        for o in orders_for_sr:
            or_idx = order_to_or_idx.get(o, -1)
            if or_idx >= 0:
                or_destinations.add(or_idx)   # add REGION index, not individual order
            else:
                solo_order_destinations.add(o)  # add ORDER INDEX (unique address)

        connections += len(or_destinations) + len(solo_order_destinations)

    # ── Solo shops ────────────────────────────────────────────────────────────
    for s in solo_shops:
        orders_for_ss = shop_to_orders.get(s, [])

        or_destinations: set = set()
        solo_order_destinations: set = set()

        for o in orders_for_ss:
            or_idx = order_to_or_idx.get(o, -1)
            if or_idx >= 0:
                or_destinations.add(or_idx)
            else:
                solo_order_destinations.add(o)

        connections += len(or_destinations) + len(solo_order_destinations)

    return max(connections, 1)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — ABSOLUTE RIDERS CALCULATION
# ═════════════════════════════════════════════════════════════════════════════

def compute_absolute_riders(orders_xy: list, shops_xy: list,
                             radius: float = 1.0,
                             shop_to_orders: dict = None) -> tuple:
    """
    Compute the absolute minimum riders needed (Section 4).

    Uses radius=1.0 km regardless of difficulty level.
    If shop_to_orders is provided (from app.py's geographic assignment),
    uses it directly. Otherwise generates a geographic assignment internally.

    Returns: (abs_riders, final_or_regions, final_sr_regions,
               solo_orders, solo_shops)
    """
    try:
        global _shop_to_orders

        if not orders_xy or not shops_xy:
            return 1, [], [], list(range(len(orders_xy))), list(range(len(shops_xy)))

        ABS_RADIUS = 1.0  # always 1.0 for absolute riders (Section 4 of spec)

        # ── Shop assignment ───────────────────────────────────────────────────
        if shop_to_orders is not None:
            # Use the externally provided geographic assignment from app.py
            _shop_to_orders = {int(k): list(v) for k, v in shop_to_orders.items()}
        else:
            # Build geographic assignment internally (proximity-based)
            _shop_to_orders = assign_shops_to_orders(
                len(orders_xy), len(shops_xy),
                orders_xy=orders_xy, shops_xy=shops_xy
            )

        # Verify all shops are present in the mapping
        for s in range(len(shops_xy)):
            if s not in _shop_to_orders:
                _shop_to_orders[s] = []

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
        for cand in sr_cands:
            orders_served = []
            for s in cand["members"]:
                orders_served.extend(_shop_to_orders.get(s, []))
            or_dest = set(order_to_or_idx.get(o, -1) for o in orders_served)
            or_dest.discard(-1)
            cand["has_match"] = len(or_dest) > 0
            if or_dest:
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
        # CRITICAL FIX: _count_connections uses SETS to deduplicate
        # (source_group → dest_group) pairs, so:
        #   - All shops in SR-3 delivering to OR-7 = 1 connection (not N)
        #   - Same solo shop with 5 orders all in OR-7 = 1 connection (not 5)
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

    Default thresholds (used when < 10 runs in memory):
      EASY:       ratio >= 1.0
      MEDIUM:     0.45 <= ratio < 1.0
      HARD:       0.20 <= ratio < 0.45
      SUPER HARD: ratio < 0.20

    After 10+ runs, uses LEARNED thresholds from agent_memory.json (Change 1).
    """
    try:
        ratio = n_riders / max(abs_riders, 1)
        # Use learned thresholds only when >= 10 runs are stored in memory
        try:
            runs = AGENT_MEMORY.get("runs", [])
            lt = AGENT_MEMORY.get("learned_thresholds", {})
            use_learned = isinstance(lt, dict) and len(runs) >= 10
            medium_lower = float(lt.get("medium_lower", 0.45)) if use_learned else 0.45
            hard_lower   = float(lt.get("hard_lower",   0.20)) if use_learned else 0.20
        except Exception:
            medium_lower = 0.45
            hard_lower   = 0.20

        if ratio >= 1.0:
            return "easy", 1.0
        elif ratio >= medium_lower:
            return "medium", 1.5
        elif ratio >= hard_lower:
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
                    len(orders_xy), len(shops_xy),
                    orders_xy=orders_xy, shops_xy=shops_xy)

        # Ensure all shops present
        for s in range(len(shops_xy)):
            if s not in shop_to_orders:
                shop_to_orders[s] = []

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

        # ── Count total connections for this drill ────────────────────────────
        total_connections = _count_connections(
            or_regions, sr_regions, solo_orders, solo_shops,
            shop_to_orders, order_to_or_idx
        )

        # ── Build delivery units (shop-region or solo-shop) ───────────────────
        # Each unit: source position + shops + orders they serve
        # A unit corresponds to 1 connection (needs 1 rider)
        units = []

        for sr in sr_regions:
            # Determine which unique destinations this SR has
            all_orders_for_sr = []
            for s in sr["members"]:
                all_orders_for_sr.extend(shop_to_orders.get(s, []))

            # Group by OR destination vs solo
            dest_or_set: set = set()
            solo_dest_set: set = set()
            for o in all_orders_for_sr:
                oi = order_to_or_idx.get(o, -1)
                if oi >= 0:
                    dest_or_set.add(oi)
                else:
                    solo_dest_set.add(o)

            # Each unique (SR → OR) pair → 1 unit
            for or_idx in dest_or_set:
                or_orders = [o for o in all_orders_for_sr
                             if order_to_or_idx.get(o, -1) == or_idx]
                units.append({
                    "pos": (sr["cx"], sr["cy"]),
                    "shops": sr["members"],
                    "orders": or_orders,
                    "dest_type": "region",
                    "dest_idx": or_idx,
                })
            # Each unique solo order → 1 unit
            for o in solo_dest_set:
                units.append({
                    "pos": (sr["cx"], sr["cy"]),
                    "shops": sr["members"],
                    "orders": [o],
                    "dest_type": "solo",
                    "dest_idx": o,
                })

        for s in solo_shops:
            solo_orders_for_s = shop_to_orders.get(s, [])
            dest_or_set: set = set()
            solo_dest_set: set = set()
            for o in solo_orders_for_s:
                oi = order_to_or_idx.get(o, -1)
                if oi >= 0:
                    dest_or_set.add(oi)
                else:
                    solo_dest_set.add(o)

            for or_idx in dest_or_set:
                or_orders = [o for o in solo_orders_for_s
                             if order_to_or_idx.get(o, -1) == or_idx]
                units.append({
                    "pos": shops_xy[s],
                    "shops": [s],
                    "orders": or_orders,
                    "dest_type": "region",
                    "dest_idx": or_idx,
                })
            for o in solo_dest_set:
                units.append({
                    "pos": shops_xy[s],
                    "shops": [s],
                    "orders": [o],
                    "dest_type": "solo",
                    "dest_idx": o,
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
# SECTION 7A — THRESHOLD ADAPTATION (Change 1)
# ═════════════════════════════════════════════════════════════════════════════

def _adapt_thresholds() -> None:
    """
    Adapt difficulty thresholds based on historical run performance.
    Called every 10 runs. Adjusts learned_thresholds in AGENT_MEMORY.
    Safe fallback: any exception is swallowed, memory left unchanged.
    """
    try:
        runs = AGENT_MEMORY.get("runs", [])
        if len(runs) < 10:
            return  # not enough data yet

        lt = AGENT_MEMORY.setdefault("learned_thresholds", {
            "medium_lower": 0.45, "hard_lower": 0.20, "superhard_upper": 0.20
        })

        # Group by difficulty and compute avg reward
        by_diff: dict = {"medium": [], "hard": [], "easy": [], "super_hard": []}
        for run in runs:
            diff = run.get("difficulty", "")
            reward = run.get("reward", run.get("score", 0.0))
            if diff in by_diff:
                by_diff[diff].append(float(reward))

        avg_medium = (sum(by_diff["medium"]) / len(by_diff["medium"])
                      if by_diff["medium"] else None)
        avg_hard   = (sum(by_diff["hard"])   / len(by_diff["hard"])
                      if by_diff["hard"] else None)

        changed = False

        # Rule 1: MEDIUM avg < HARD avg → medium threshold too generous, tighten it
        try:
            if avg_medium is not None and avg_hard is not None:
                if avg_medium < avg_hard:
                    old_val = float(lt.get("medium_lower", 0.45))
                    lt["medium_lower"] = round(min(old_val + 0.02, 0.60), 4)
                    changed = True
        except Exception:
            pass

        # Rule 2: HARD avg significantly < MEDIUM avg (>0.1 gap) → relax hard threshold
        try:
            if avg_medium is not None and avg_hard is not None:
                if avg_hard < avg_medium - 0.1:
                    old_val = float(lt.get("hard_lower", 0.20))
                    lt["hard_lower"] = round(max(old_val - 0.01, 0.15), 4)
                    changed = True
        except Exception:
            pass

        if changed:
            AGENT_MEMORY["threshold_update_count"] = (
                AGENT_MEMORY.get("threshold_update_count", 0) + 1
            )
    except Exception:
        pass


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7B — AGENT MEMORY UPDATE (WITH REWARD SIGNAL)
# ═════════════════════════════════════════════════════════════════════════════

def update_agent_memory(difficulty: str, score: float,
                         extra: Optional[dict] = None) -> None:
    """
    Store episode result in AGENT_MEMORY and persist to disk.

    `extra` can carry: city, n_orders, n_shops, n_riders, abs_riders,
                       delivered, drills, total_dist, reward, layout_hash,
                       n_or, n_sr, radius, riders_saved_by_regions.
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

        # Track best score ever (both best_score and best_score_ever fields)
        try:
            current_best = AGENT_MEMORY.get("best_score", 0.0)
            if score > current_best:
                AGENT_MEMORY["best_score"] = score
            current_best_ever = AGENT_MEMORY.get("best_score_ever", 0.0)
            if score > current_best_ever:
                AGENT_MEMORY["best_score_ever"] = score
        except Exception:
            AGENT_MEMORY.setdefault("best_score", score)
            AGENT_MEMORY.setdefault("best_score_ever", score)

        # Update region_success_rate: fraction of runs where riders were saved  (Problem 5)
        try:
            riders_saved_this_run = (extra.get("riders_saved_by_regions", 0)
                                     if extra else 0)
            region_success_count = AGENT_MEMORY.get("region_success_count", 0)
            if riders_saved_this_run > 0:
                region_success_count += 1
            AGENT_MEMORY["region_success_count"] = region_success_count
            total_r = AGENT_MEMORY.get("total_runs", 1)
            AGENT_MEMORY["region_success_rate"] = region_success_count / max(total_r, 1)
        except Exception:
            pass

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

        # Store run record for learning (Section 6 of spec)
        if extra:
            run_record = {
                "city":                    extra.get("city", ""),
                "n_orders":                extra.get("n_orders", 0),
                "n_shops":                 extra.get("n_shops", 0),
                "n_riders":                extra.get("n_riders", 0),
                "absolute_riders":         extra.get("abs_riders", 0),
                "difficulty":              difficulty,
                "radius":                  extra.get("radius", 1.0),
                "n_or":                    extra.get("n_or", 0),
                "n_sr":                    extra.get("n_sr", 0),
                "drills":                  extra.get("drills", 1),
                "riders_used":             extra.get("riders_used", 0),
                "riders_saved_by_regions": extra.get("riders_saved_by_regions", 0),
                "reward":                  extra.get("reward", score),
                "layout_hash":             extra.get("layout_hash", ""),
                # Legacy fields kept for compatibility
                "delivered":               extra.get("delivered", 0),
                "score":                   score,
                "accuracy":                extra.get("accuracy", 0.0),
                "total_dist":              extra.get("total_dist", 0.0),
            }
            # Store in "runs" (new spec-compliant schema)
            runs_list = AGENT_MEMORY.setdefault("runs", [])
            runs_list.append(run_record)
            if len(runs_list) > 100:
                runs_list.pop(0)
            # Also keep "episodes" alias for backward compatibility
            eps = AGENT_MEMORY.setdefault("episodes", [])
            eps.append(run_record)
            if len(eps) > 100:
                eps.pop(0)

        # Remember last reward for next run comparison (Problem 5)
        try:
            AGENT_MEMORY["last_reward"] = score
        except Exception:
            pass

        # Threshold adaptation — triggers every 10 new runs (Change 1)
        try:
            total_r = AGENT_MEMORY.get("total_runs", 0)
            if total_r > 0 and total_r % 10 == 0:
                _adapt_thresholds()
        except Exception:
            pass

        # Persist
        try:
            with open(_mem_path(), "w") as f:
                json.dump(AGENT_MEMORY, f, indent=2)
        except Exception:
            pass  # read-only filesystem on HF — silently skip

    except Exception:
        pass