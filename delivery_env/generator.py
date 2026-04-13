"""
generator.py - Correct Region Building & Agent Logic
Fundamental goal: minimize riders by forming order regions and shop regions.
"""
import math
import random
import json
import os
from collections import defaultdict

# ─────────────────────────────────────────────────────────────
# AGENT MEMORY
# ─────────────────────────────────────────────────────────────
AGENT_MEMORY = {
    "total_runs": 0,
    "difficulty_history": {
        "easy":       {"runs": [], "avg_score": 0.0, "threshold_pct": 1.0},
        "medium":     {"runs": [], "avg_score": 0.0, "threshold_range": [0.45, 0.99]},
        "hard":       {"runs": [], "avg_score": 0.0, "threshold_range": [0.20, 0.45]},
        "super_hard": {"runs": [], "avg_score": 0.0, "threshold_pct": 0.20}
    },
    "region_success_rate": 0.0,
    "last_10_scores": [],
    "strategy": "normal",
    "improvement_count": 0,
    "regression_count": 0,
    "successful_region_deliveries": 0,
    "total_regions_formed": 0,
}

try:
    with open("/app/agent_memory.json", "r") as _f:
        _loaded = json.load(_f)
        AGENT_MEMORY.update(_loaded)
except Exception:
    try:
        _MEMORY_FILE = os.path.join(os.path.dirname(__file__), "..", "agent_memory.json")
        with open(_MEMORY_FILE, "r") as _f:
            _loaded = json.load(_f)
            AGENT_MEMORY.update(_loaded)
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────
# REWARD LOG
# ─────────────────────────────────────────────────────────────
REWARD_LOG = {
    "accumulated": 0.0,
    "events": []
}

# Used by app.py to pass the shared o2s_map to compute_absolute_riders
SHARED_O2S_MAP = None
LAST_BREAKDOWN_STRING = ""

CITY_BOUNDS = {
    "Indore":    (22.60, 22.85, 75.75, 76.05),
    "Mumbai":    (18.85, 19.30, 72.75, 73.05),
    "Delhi":     (28.40, 28.90, 76.80, 77.40),
    "Bengaluru": (12.82, 13.18, 77.45, 77.75),
    "Chennai":   (12.90, 13.20, 80.15, 80.35),
    "Hyderabad": (17.25, 17.55, 78.35, 78.65),
    "Kolkata":   (22.40, 22.70, 88.25, 88.55),
}

# ─────────────────────────────────────────────────────────────
# BASIC HELPERS
# ─────────────────────────────────────────────────────────────
def reset_rewards():
    REWARD_LOG["accumulated"] = 0.0
    REWARD_LOG["events"] = []


def add_reward(val):
    REWARD_LOG["accumulated"] += val


def euclidean_km(p1, p2):
    """Return Euclidean distance in km between two (x, y) points."""
    try:
        if p1 == p2:
            return 0.0001
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
    except Exception:
        return 0.0001


# ─────────────────────────────────────────────────────────────
# STEP 0: SHOP-TO-ORDER ASSIGNMENT (helper used internally)
# ─────────────────────────────────────────────────────────────
def make_o2s_map(n_orders, n_shops):
    """
    Build a valid assignment: every shop serves >= 1 order,
    every order served by exactly 1 shop.
    Returns o2s_map {order_idx: shop_idx}.
    """
    try:
        o2s_map = {}
        unassigned = list(range(n_orders))
        random.shuffle(unassigned)
        for s in range(n_shops):
            if unassigned:
                o = unassigned.pop()
                o2s_map[o] = s
        for o in unassigned:
            o2s_map[o] = random.randint(0, n_shops - 1)
        return o2s_map
    except Exception:
        return {o: 0 for o in range(n_orders)}


def invert_o2s(o2s_map, n_shops):
    """Build {shop_idx: [order_idx, ...]} from {order_idx: shop_idx}."""
    s2o = defaultdict(list)
    for o, s in o2s_map.items():
        s2o[s].append(o)
    # ensure every shop appears (even if empty)
    for s in range(n_shops):
        _ = s2o[s]
    return dict(s2o)


# ─────────────────────────────────────────────────────────────
# SHARED GEOMETRY: build_circular_regions
# ─────────────────────────────────────────────────────────────
def build_circular_regions(points_xy, radius, min_members=2):
    """
    Generate ALL distinct candidate circular regions from a set of 2-D km points.
    Returns list of dicts: [{"cx", "cy", "radius", "members":[sorted indices]}, ...]
    These are CANDIDATES only — caller selects / validates.
    """
    try:
        candidates = {}          # frozenset(members) -> {"cx","cy"}
        n = len(points_xy)
        for i in range(n):
            for j in range(i + 1, n):
                xi, yi = points_xy[i]
                xj, yj = points_xy[j]
                dist = euclidean_km(points_xy[i], points_xy[j])
                if dist > 2 * radius:
                    continue
                centers = [
                    (xi, yi),
                    (xj, yj),
                    ((xi + xj) / 2.0, (yi + yj) / 2.0),
                    (xi + 0.25 * (xj - xi), yi + 0.25 * (yj - yi)),
                    (xi + 0.75 * (xj - xi), yi + 0.75 * (yj - yi)),
                ]
                for cx, cy in centers:
                    members = frozenset(
                        k for k in range(n)
                        if euclidean_km(points_xy[k], (cx, cy)) <= radius + 1e-9
                    )
                    if len(members) >= min_members and members not in candidates:
                        candidates[members] = {"cx": cx, "cy": cy}

        result = []
        for members_fs, info in candidates.items():
            result.append({
                "cx": info["cx"],
                "cy": info["cy"],
                "radius": radius,
                "members": sorted(list(members_fs)),
            })
        return result
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────
# STEP 1: BUILD ORDER REGIONS
# ─────────────────────────────────────────────────────────────
def _pairwise_dist_sum(members, points_xy):
    """Sum of all pairwise Euclidean distances among members."""
    total = 0.0
    m = list(members)
    for a in range(len(m)):
        for b in range(a + 1, len(m)):
            total += euclidean_km(points_xy[m[a]], points_xy[m[b]])
    return total


def build_order_regions(orders_xy, radius, o2s_map):
    """
    Build non-overlapping order regions using geometric candidates.
    Returns (final_order_regions, solo_orders).
    final_order_regions: list of dicts with keys cx, cy, radius, members
    solo_orders: list of order indices not in any region
    """
    try:
        n = len(orders_xy)
        candidates = build_circular_regions(orders_xy, radius, min_members=2)

        # Score candidates: more members better, tighter (lower dist) better
        def score_candidate(c):
            m = c["members"]
            return (-len(m), _pairwise_dist_sum(m, orders_xy))

        candidates.sort(key=score_candidate)

        assigned_orders = set()
        final_regions = []

        for c in candidates:
            m_set = set(c["members"])
            overlap = m_set & assigned_orders
            if len(overlap) == 0:
                # No overlap — accept fully
                final_regions.append(c)
                assigned_orders |= m_set
            elif 0 < len(overlap) < len(m_set):
                # Partial overlap — try remaining subset
                remaining = sorted(m_set - assigned_orders)
                if len(remaining) >= 2:
                    # Check if remaining fits inside radius of their centroid
                    cx_r = sum(orders_xy[o][0] for o in remaining) / len(remaining)
                    cy_r = sum(orders_xy[o][1] for o in remaining) / len(remaining)
                    if all(euclidean_km(orders_xy[o], (cx_r, cy_r)) <= radius + 1e-9
                           for o in remaining):
                        sub = {
                            "cx": cx_r, "cy": cy_r,
                            "radius": radius, "members": remaining
                        }
                        final_regions.append(sub)
                        assigned_orders |= set(remaining)
            # else: fully overlapping — skip

        solo_orders = [o for o in range(n) if o not in assigned_orders]
        return final_regions, solo_orders
    except Exception:
        return [], list(range(len(orders_xy)))


# ─────────────────────────────────────────────────────────────
# STEP 2: BUILD SHOP REGIONS
# ─────────────────────────────────────────────────────────────
def build_shop_regions(shops_xy, radius, o2s_map, or_regions):
    """
    Build non-overlapping shop regions.
    A shop region is VALID only if all orders served by its member shops
    belong to the SAME order region OR are all solo orders.

    Returns (final_shop_regions, solo_shops).
    """
    try:
        n_shops = len(shops_xy)

        # Build order→region lookup
        order_region_map = {}   # order_idx -> or_region_idx
        for idx, r in enumerate(or_regions):
            for o in r["members"]:
                order_region_map[o] = idx

        candidates = build_circular_regions(shops_xy, radius, min_members=2)

        valid_candidates = []
        for c in candidates:
            m_shops = c["members"]
            # Gather all orders served by these shops
            orders_served = []
            for s in m_shops:
                orders_served.extend(
                    [o for o, shp in o2s_map.items() if shp == s]
                )
            # Which order regions do they touch?
            regions_touched = set()
            for o in orders_served:
                if o in order_region_map:
                    regions_touched.add(order_region_map[o])

            # Valid only if <= 1 distinct order region touched
            if len(regions_touched) <= 1:
                c["orders_served_count"] = len(orders_served)
                valid_candidates.append(c)

        # Sort: more shops is better, tighter is better
        def score_shop_candidate(c):
            m = c["members"]
            return (-len(m), _pairwise_dist_sum(m, shops_xy))

        valid_candidates.sort(key=score_shop_candidate)

        assigned_shops = set()
        final_regions = []

        for c in valid_candidates:
            m_set = set(c["members"])
            overlap = m_set & assigned_shops
            if len(overlap) == 0:
                final_regions.append(c)
                assigned_shops |= m_set
            elif 0 < len(overlap) < len(m_set):
                remaining = sorted(m_set - assigned_shops)
                if len(remaining) >= 2:
                    cx_r = sum(shops_xy[s][0] for s in remaining) / len(remaining)
                    cy_r = sum(shops_xy[s][1] for s in remaining) / len(remaining)
                    if all(euclidean_km(shops_xy[s], (cx_r, cy_r)) <= radius + 1e-9
                           for s in remaining):
                        # Re-validate subset
                        orders_sub = []
                        for s in remaining:
                            orders_sub.extend(
                                [o for o, shp in o2s_map.items() if shp == s]
                            )
                        regions_sub = set()
                        for o in orders_sub:
                            if o in order_region_map:
                                regions_sub.add(order_region_map[o])
                        if len(regions_sub) <= 1:
                            sub = {
                                "cx": cx_r, "cy": cy_r,
                                "radius": radius, "members": remaining,
                                "orders_served_count": len(orders_sub),
                            }
                            final_regions.append(sub)
                            assigned_shops |= set(remaining)
            # else: fully overlapping — skip

        solo_shops = [s for s in range(n_shops) if s not in assigned_shops]
        return final_regions, solo_shops
    except Exception:
        return [], list(range(len(shops_xy)))


# ─────────────────────────────────────────────────────────────
# RESOLVE ORDER REGIONS (kept for backward compat — delegates)
# ─────────────────────────────────────────────────────────────
def resolve_order_regions(candidates_orders, order_positions, shops_positions, o2s_map, radius):
    """Legacy wrapper — runs greedy selection on pre-built candidates."""
    try:
        for c in candidates_orders:
            m = c["members"]
            c["internal_dist"] = _pairwise_dist_sum(m, order_positions)
            c_shops = list(set(o2s_map.get(o, 0) for o in m))
            c["shop_heuristic_score"] = len(c_shops)

        candidates_orders.sort(
            key=lambda c: (-len(c["members"]), -c.get("shop_heuristic_score", 0),
                           c.get("internal_dist", 0))
        )

        kept = []
        assigned = set()
        for c in candidates_orders:
            if any(m in assigned for m in c["members"]):
                continue
            kept.append(c)
            assigned.update(c["members"])

        solo = [i for i in range(len(order_positions)) if i not in assigned]
        return kept, solo
    except Exception:
        return [], list(range(len(order_positions)))


def resolve_shop_regions(candidates_shops, shop_positions, o2s_map, order_region_map, radius):
    """Legacy wrapper — runs validated greedy selection on pre-built candidates."""
    try:
        valid = []
        for c in candidates_shops:
            shops_in_c = c["members"]
            orders_served = set()
            for s in shops_in_c:
                orders_served.update([o for o, shp in o2s_map.items() if shp == s])
            region_ids = set()
            for o in orders_served:
                if o in order_region_map:
                    region_ids.add(order_region_map[o])
            if len(region_ids) <= 1:
                c["orders_served_count"] = len(orders_served)
                c["internal_dist"] = _pairwise_dist_sum(c["members"], shop_positions)
                valid.append(c)

        valid.sort(
            key=lambda c: (-len(c["members"]), -c.get("orders_served_count", 0),
                           c.get("internal_dist", 0))
        )

        kept = []
        assigned = set()
        for c in valid:
            if any(m in assigned for m in c["members"]):
                continue
            kept.append(c)
            assigned.update(c["members"])

        solo = [i for i in range(len(shop_positions)) if i not in assigned]
        return kept, solo
    except Exception:
        return [], list(range(len(shop_positions)))


# ─────────────────────────────────────────────────────────────
# STEP 3: COMPUTE ABSOLUTE RIDERS
# ─────────────────────────────────────────────────────────────
def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    """
    Compute the minimum number of riders needed (absolute lower bound).
    Always uses radius=1.0 km. Recalculates fresh every call.

    Returns:
      (abs_riders, or_regions, sr_regions, solo_orders, solo_shops)
    """
    global SHARED_O2S_MAP, LAST_BREAKDOWN_STRING
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)

        # Use shared o2s_map if it matches current order count
        if SHARED_O2S_MAP is not None and len(SHARED_O2S_MAP) == n_orders:
            o2s_map = SHARED_O2S_MAP
        else:
            o2s_map = make_o2s_map(n_orders, n_shops)

        # Build regions at 1.0 km
        or_regions, solo_orders = build_order_regions(orders_xy, radius, o2s_map)

        # Build order_region_map for shop region validation
        order_region_map = {}
        for idx, r in enumerate(or_regions):
            for o in r["members"]:
                order_region_map[o] = idx

        sr_regions, solo_shops = build_shop_regions(shops_xy, radius, o2s_map, or_regions)

        # Count connections (each connection = 1 rider)
        connection_count = 0
        connection_descriptions = []

        for sr in sr_regions:
            orders_served = []
            for s in sr["members"]:
                orders_served.extend([o for o, shp in o2s_map.items() if shp == s])

            # Group by order region
            or_groups = defaultdict(list)
            solo_in_sr = []
            for o in orders_served:
                if o in order_region_map:
                    or_groups[order_region_map[o]].append(o)
                else:
                    solo_in_sr.append(o)

            for r_id, _ in or_groups.items():
                connection_count += 1
                connection_descriptions.append(
                    f"SR({','.join(map(str, sr['members']))})"
                    f"\u2192OR({','.join(map(str, or_regions[r_id]['members']))})"
                )
            for o in solo_in_sr:
                connection_count += 1
                connection_descriptions.append(
                    f"SR({','.join(map(str, sr['members']))})\u2192Order{o}"
                )

        for s in solo_shops:
            orders_served = [o for o, shp in o2s_map.items() if shp == s]
            or_groups = defaultdict(list)
            solo_served = []
            for o in orders_served:
                if o in order_region_map:
                    or_groups[order_region_map[o]].append(o)
                else:
                    solo_served.append(o)

            for r_id, _ in or_groups.items():
                connection_count += 1
                connection_descriptions.append(
                    f"Shop{s}\u2192OR({','.join(map(str, or_regions[r_id]['members']))})"
                )
            for o in solo_served:
                connection_count += 1
                connection_descriptions.append(f"Shop{s}\u2192Order{o}")

        abs_riders = max(1, connection_count)
        LAST_BREAKDOWN_STRING = (
            f"{abs_riders} connections: " + " | ".join(connection_descriptions)
        )

        return abs_riders, or_regions, sr_regions, solo_orders, solo_shops

    except Exception as e:
        LAST_BREAKDOWN_STRING = f"Error: {str(e)}"
        return 1, [], [], [], []


# ─────────────────────────────────────────────────────────────
# STEP 4: DECIDE DIFFICULTY (adaptive)
# ─────────────────────────────────────────────────────────────
def decide_difficulty(n_riders, absolute_riders):
    """
    Based on n_riders / absolute_riders ratio and learned thresholds,
    return (difficulty_str, radius_km).
    """
    try:
        ratio = n_riders / max(absolute_riders, 1)
        dh = AGENT_MEMORY.get("difficulty_history", {})
        easy_t   = dh.get("easy",   {}).get("threshold_pct",    1.0)
        med_lo, med_hi   = dh.get("medium", {}).get("threshold_range", [0.45, 0.99])
        hard_lo, hard_hi = dh.get("hard",   {}).get("threshold_range", [0.20, 0.45])

        if ratio >= easy_t:   return ("easy",       1.0)
        elif ratio >= med_lo: return ("medium",      1.5)
        elif ratio >= hard_lo: return ("hard",       2.0)
        else:                  return ("super_hard", 2.5)
    except Exception:
        return ("easy", 1.0)


# ─────────────────────────────────────────────────────────────
# STEP 5: RUN DELIVERY DRILL
# ─────────────────────────────────────────────────────────────
def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    """
    Allocate riders to shop_units using iterative dispute resolution.

    Returns:
      (delivered_local, undelivered_local, rider_asgn,
       idle_riders, or_regions, sr_regions)

    rider_asgn: {rider_idx(int): {"shops": [...], "orders": [...]}}
    """
    try:
        o2s_map   = context.get("o2s_map",   {})
        drill_num = context.get("drill_num",  1)

        n_orders = len(orders_xy)
        n_shops  = len(shops_xy)
        n_riders = len(riders_xy)

        # ── 1. Build regions at drill radius ──────────────────
        or_regions, solo_orders = build_order_regions(orders_xy, radius, o2s_map)

        order_region_map = {}
        for idx, r in enumerate(or_regions):
            for o in r["members"]:
                order_region_map[o] = idx

        sr_regions, solo_shops = build_shop_regions(shops_xy, radius, o2s_map, or_regions)

        # ── Region rewards ────────────────────────────────────
        for reg in or_regions:
            add_reward(0.5)
            if len(reg["members"]) > 2:
                add_reward(0.1 * (len(reg["members"]) - 2))
        for reg in sr_regions:
            add_reward(0.5)
            if len(reg["members"]) > 2:
                add_reward(0.1 * (len(reg["members"]) - 2))

        add_reward(-0.1 * len(solo_orders))
        add_reward(-0.1 * len(solo_shops))

        # ── 2. Create shop_units ──────────────────────────────
        # Each shop_unit is either a shop_region (centroid) or a solo shop.
        shop_units = []

        for sr in sr_regions:
            members = sr["members"]
            avg_x = sum(shops_xy[s][0] for s in members) / len(members)
            avg_y = sum(shops_xy[s][1] for s in members) / len(members)
            orders_served = set()
            for s in members:
                for o, shp in o2s_map.items():
                    if shp == s:
                        orders_served.add(o)
            shop_units.append({
                "pos":       (avg_x, avg_y),
                "shops":     list(members),
                "orders":    list(orders_served),
                "is_region": True,
            })

        for s in solo_shops:
            s_pos = shops_xy[s] if s < n_shops else (0.0, 0.0)
            orders_served = [o for o, shp in o2s_map.items() if shp == s]
            shop_units.append({
                "pos":       s_pos,
                "shops":     [s],
                "orders":    orders_served,
                "is_region": False,
            })

        # ── 3. Rider allocation with dispute resolution ───────
        def _safe_dist(p1, p2):
            d = euclidean_km(p1, p2)
            return 0.0001 if d == 0.0 else d

        unassigned_units  = list(range(len(shop_units)))   # indices into shop_units
        unassigned_riders = list(range(n_riders))
        rider_asgn = {}

        while unassigned_units and unassigned_riders:
            # Each unit sorts unassigned riders by distance (preference list)
            preferences = {}
            for u_idx in unassigned_units:
                unit_pos = shop_units[u_idx]["pos"]
                preferences[u_idx] = sorted(
                    unassigned_riders,
                    key=lambda r: _safe_dist(unit_pos, riders_xy[r])
                )

            # Each unit claims its first-choice rider
            claimed = defaultdict(list)   # rider -> [u_idx, ...]
            for u_idx in unassigned_units:
                if preferences[u_idx]:
                    claimed[preferences[u_idx][0]].append(u_idx)

            assigned_units_this_round  = set()
            assigned_riders_this_round = set()

            for rider, wanting in claimed.items():
                if len(wanting) == 1:
                    # No dispute
                    winner = wanting[0]
                else:
                    # Dispute: give rider to the unit with the WORST 2nd option
                    # (unit that suffers most if it loses this rider)
                    def worst_2nd(u_idx):
                        prefs = preferences[u_idx]
                        if len(prefs) >= 2:
                            return _safe_dist(
                                shop_units[u_idx]["pos"],
                                riders_xy[prefs[1]]
                            )
                        return float("inf")

                    winner = max(wanting, key=worst_2nd)

                unit = shop_units[winner]
                rider_asgn[int(rider)] = {
                    "shops":  list(unit["shops"]),
                    "orders": list(unit["orders"]),
                }
                assigned_units_this_round.add(winner)
                assigned_riders_this_round.add(rider)

            unassigned_units  = [u for u in unassigned_units  if u not in assigned_units_this_round]
            unassigned_riders = [r for r in unassigned_riders if r not in assigned_riders_this_round]

        # ── 4. Delivered / undelivered ────────────────────────
        delivered_set = set()
        for rider, info in rider_asgn.items():
            delivered_set.update(info["orders"])
            add_reward(1.0 * len(info["orders"]))
            if len(info["orders"]) >= 3:
                add_reward(0.2)

        delivered_local   = list(delivered_set)
        undelivered_local = [o for o in range(n_orders) if o not in delivered_set]

        add_reward(-0.5 * len(undelivered_local))

        # ── 5. Idle riders ────────────────────────────────────
        assigned_rider_set = set(rider_asgn.keys())
        idle_riders = [r for r in range(n_riders) if r not in assigned_rider_set]
        add_reward(-0.2 * len(idle_riders))

        # Bonus rewards
        if drill_num == 1 and not undelivered_local:
            add_reward(0.5)
        if not idle_riders:
            add_reward(0.1)
        if drill_num > 1:
            add_reward(-0.1)

        # ── 6. Update agent memory region stats ───────────────
        succ_reg = sum(
            1 for r in or_regions
            if set(r["members"]).issubset(delivered_set)
        )
        AGENT_MEMORY.setdefault("successful_region_deliveries", 0)
        AGENT_MEMORY.setdefault("total_regions_formed", 0)
        AGENT_MEMORY["successful_region_deliveries"] += succ_reg
        AGENT_MEMORY["total_regions_formed"] += len(or_regions)
        if AGENT_MEMORY["total_regions_formed"] > 0:
            AGENT_MEMORY["region_success_rate"] = (
                AGENT_MEMORY["successful_region_deliveries"]
                / AGENT_MEMORY["total_regions_formed"]
            )

        return (delivered_local, undelivered_local,
                rider_asgn, idle_riders, or_regions, sr_regions)

    except Exception:
        return ([], list(range(len(orders_xy))),
                {}, list(range(len(riders_xy))), [], [])


# ─────────────────────────────────────────────────────────────
# STEP 6: AGENT MEMORY UPDATE
# ─────────────────────────────────────────────────────────────
def update_agent_memory(difficulty, score):
    """Record episode score and adapt difficulty thresholds."""
    try:
        AGENT_MEMORY["total_runs"] += 1

        scores = AGENT_MEMORY.setdefault("last_10_scores", [])
        scores.append(score)
        if len(scores) > 10:
            scores.pop(0)

        dh = AGENT_MEMORY["difficulty_history"][difficulty]
        dh.setdefault("runs", [])
        dh["runs"].append(score)
        if len(dh["runs"]) > 20:
            dh["runs"].pop(0)
        dh["avg_score"] = sum(dh["runs"]) / len(dh["runs"])

        if len(dh["runs"]) >= 5:
            avg = dh["avg_score"]
            if difficulty == "easy":
                if avg > 0.88:
                    dh["threshold_pct"] = min(1.5, dh["threshold_pct"] + 0.05)
                elif avg < 0.60:
                    dh["threshold_pct"] = max(0.8, dh["threshold_pct"] - 0.05)
            elif difficulty == "medium":
                lo, hi = dh.get("threshold_range", [0.45, 0.99])
                if avg > 0.85:
                    dh["threshold_range"] = [min(lo + 0.03, 0.70), hi]
                elif avg < 0.50:
                    dh["threshold_range"] = [max(lo - 0.03, 0.10), hi]
            elif difficulty == "hard":
                lo, hi = dh.get("threshold_range", [0.20, 0.45])
                if avg > 0.85:
                    dh["threshold_range"] = [min(lo + 0.03, 0.40), hi]
                elif avg < 0.50:
                    dh["threshold_range"] = [max(lo - 0.03, 0.10), hi]

        if len(scores) >= 2:
            prev_avg = sum(scores[:-1]) / (len(scores) - 1)
            if score > prev_avg:
                AGENT_MEMORY["improvement_count"] = AGENT_MEMORY.get("improvement_count", 0) + 1
            else:
                AGENT_MEMORY["regression_count"] = AGENT_MEMORY.get("regression_count", 0) + 1

        try:
            with open("/app/agent_memory.json", "w") as f:
                json.dump(AGENT_MEMORY, f)
        except Exception:
            try:
                mpath = os.path.join(os.path.dirname(__file__), "..", "agent_memory.json")
                with open(mpath, "w") as f:
                    json.dump(AGENT_MEMORY, f)
            except Exception:
                pass
    except Exception:
        pass