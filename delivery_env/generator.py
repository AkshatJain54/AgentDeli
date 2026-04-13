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
    try:
        if p1 == p2:
            return 0.0001
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
    except Exception:
        return 0.0001

def get_city_km_bounds(city):
    return CITY_BOUNDS.get(city, (0.0, 10.0, 0.0, 10.0))

def generate_random_positions(n, city="Indore"):
    bounds = get_city_km_bounds(city)
    return [(random.uniform(bounds[0], bounds[1]), random.uniform(bounds[2], bounds[3])) for _ in range(n)]

# ─────────────────────────────────────────────────────────────
# STEP 0: SHOP-TO-ORDER ASSIGNMENT
# ─────────────────────────────────────────────────────────────
def make_o2s_map(n_orders, n_shops):
    try:
        o2s_map = {}
        unassigned = list(range(n_orders))
        random.shuffle(unassigned)
        shops_list = list(range(n_shops))
        random.shuffle(shops_list)
        
        # assign one order to each shop
        for s in shops_list:
            if unassigned:
                o = unassigned.pop()
                o2s_map[o] = s
                
        # assign remaining orders randomly
        for o in unassigned:
            o2s_map[o] = random.choice(shops_list)
            
        return o2s_map
    except Exception:
        return {o: 0 for o in range(n_orders)}

def invert_o2s(o2s_map, n_shops):
    s2o = defaultdict(list)
    for o, s in o2s_map.items():
        s2o[s].append(o)
    for s in range(n_shops):
        _ = s2o[s]
    return dict(s2o)

# ─────────────────────────────────────────────────────────────
# SHARED GEOMETRY
# ─────────────────────────────────────────────────────────────
def build_circular_regions(points_xy, radius, min_members=2):
    try:
        candidates = {}          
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

def _pairwise_dist_sum(members, points_xy):
    total = 0.0
    m = list(members)
    for a in range(len(m)):
        for b in range(a + 1, len(m)):
            total += euclidean_km(points_xy[m[a]], points_xy[m[b]])
    return total

# ─────────────────────────────────────────────────────────────
# STEP 1: BUILD ORDER REGIONS
# ─────────────────────────────────────────────────────────────
def build_order_regions(orders_xy, radius, o2s_map):
    try:
        n = len(orders_xy)
        candidates = build_circular_regions(orders_xy, radius, min_members=2)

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
                final_regions.append(c)
                assigned_orders |= m_set
            elif 0 < len(overlap) < len(m_set):
                remaining = sorted(m_set - assigned_orders)
                if len(remaining) >= 2:
                    cx_r = sum(orders_xy[o][0] for o in remaining) / len(remaining)
                    cy_r = sum(orders_xy[o][1] for o in remaining) / len(remaining)
                    if all(euclidean_km(orders_xy[o], (cx_r, cy_r)) <= radius + 1e-9 for o in remaining):
                        sub = {
                            "cx": cx_r, "cy": cy_r,
                            "radius": radius, "members": remaining
                        }
                        final_regions.append(sub)
                        assigned_orders |= set(remaining)

        solo_orders = [o for o in range(n) if o not in assigned_orders]
        return final_regions, solo_orders
    except Exception:
        return [], list(range(len(orders_xy)))

# ─────────────────────────────────────────────────────────────
# STEP 2: BUILD SHOP REGIONS
# ─────────────────────────────────────────────────────────────
def build_shop_regions(shops_xy, radius, o2s_map, or_regions):
    try:
        n_shops = len(shops_xy)
        candidates = build_circular_regions(shops_xy, radius, min_members=2)

        def score_candidate(c):
            m = c["members"]
            return (-len(m), _pairwise_dist_sum(m, shops_xy))

        candidates.sort(key=score_candidate)

        assigned_shops = set()
        final_regions = []

        for c in candidates:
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
                    if all(euclidean_km(shops_xy[s], (cx_r, cy_r)) <= radius + 1e-9 for s in remaining):
                        sub = {
                            "cx": cx_r, "cy": cy_r,
                            "radius": radius, "members": remaining
                        }
                        final_regions.append(sub)
                        assigned_shops |= set(remaining)

        solo_shops = [s for s in range(n_shops) if s not in assigned_shops]
        return final_regions, solo_shops
    except Exception:
        return [], list(range(len(shops_xy)))

# ─────────────────────────────────────────────────────────────
# LEGACY RESOLVERS (kept for signature compatibility)
# ─────────────────────────────────────────────────────────────
def resolve_order_regions(candidates_orders, order_positions, shops_positions, o2s_map, radius):
    return [], list(range(len(order_positions)))

def resolve_shop_regions(candidates_shops, shop_positions, o2s_map, order_region_map, radius):
    return [], list(range(len(shop_positions)))

# ─────────────────────────────────────────────────────────────
# STEP 3: COMPUTE ABSOLUTE RIDERS
# ─────────────────────────────────────────────────────────────
def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    global SHARED_O2S_MAP, LAST_BREAKDOWN_STRING
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)

        if SHARED_O2S_MAP is not None and len(SHARED_O2S_MAP) == n_orders:
            o2s_map = SHARED_O2S_MAP
        else:
            o2s_map = make_o2s_map(n_orders, n_shops)

        or_regions, solo_orders = build_order_regions(orders_xy, radius, o2s_map)

        order_region_map = {}
        for idx, r in enumerate(or_regions):
            for o in r["members"]:
                order_region_map[o] = idx

        sr_regions, solo_shops = build_shop_regions(shops_xy, radius, o2s_map, or_regions)

        connection_count = 0
        connection_descriptions = []

        for sr in sr_regions:
            orders_served = []
            for s in sr["members"]:
                orders_served.extend([o for o, shp in o2s_map.items() if shp == s])

            or_groups = defaultdict(list)
            solo_in_sr = []
            for o in orders_served:
                if o in order_region_map:
                    or_groups[order_region_map[o]].append(o)
                else:
                    solo_in_sr.append(o)

            # Each distinct order region is 1 connection
            for r_id, orders in or_groups.items():
                connection_count += 1
                involved_shops = sorted(list(set([o2s_map[o] for o in orders])))
                connection_descriptions.append(
                    f"SR({','.join(map(str, involved_shops))})"
                    f"\u2192OR({','.join(map(str, or_regions[r_id]['members']))})"
                )
            # Each solo order is 1 connection 
            for o in solo_in_sr:
                connection_count += 1
                s = o2s_map[o]
                connection_descriptions.append(f"SR({s})\u2192Order{o}")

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
# STEP 4: DECIDE DIFFICULTY
# ─────────────────────────────────────────────────────────────
def decide_difficulty(n_riders, absolute_riders):
    try:
        ratio = (n_riders + 1e-9) / max(absolute_riders, 1)
        if ratio >= 1.0:    return ("easy",       1.0)
        elif ratio >= 0.45: return ("medium",     1.5)
        elif ratio >= 0.20: return ("hard",       2.0)
        else:               return ("super_hard", 2.5)
    except Exception:
        return ("easy", 1.0)

# ─────────────────────────────────────────────────────────────
# STEP 5: RUN DELIVERY DRILL
# ─────────────────────────────────────────────────────────────
def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        o2s_map   = context.get("o2s_map",   {})
        drill_num = context.get("drill_num",  1)

        n_orders = len(orders_xy)
        n_shops  = len(shops_xy)
        n_riders = len(riders_xy)

        or_regions, solo_orders = build_order_regions(orders_xy, radius, o2s_map)

        order_region_map = {}
        for idx, r in enumerate(or_regions):
            for o in r["members"]:
                order_region_map[o] = idx

        sr_regions, solo_shops = build_shop_regions(shops_xy, radius, o2s_map, or_regions)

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

        # Create delivery tasks
        shop_units = []
        def process_shops_for_tasks(members):
            orders_served = []
            for s in members:
                orders_served.extend([o for o, shp in o2s_map.items() if shp == s])
                
            or_groups = defaultdict(list)
            solo_served = []
            
            for o in orders_served:
                if o in order_region_map:
                    or_groups[order_region_map[o]].append(o)
                else:
                    solo_served.append(o)
                    
            for r_id, orders in or_groups.items():
                involved_shops = list(set([o2s_map[o] for o in orders]))
                avg_x = sum(shops_xy[s][0] for s in involved_shops) / max(1, len(involved_shops))
                avg_y = sum(shops_xy[s][1] for s in involved_shops) / max(1, len(involved_shops))
                shop_units.append({
                    "pos": (avg_x, avg_y),
                    "shops": involved_shops,
                    "orders": orders,
                    "is_region": True if len(involved_shops) > 1 else False
                })
                
            for o in solo_served:
                s = o2s_map[o]
                s_pos = shops_xy[s] if s < n_shops else (0.0, 0.0)
                shop_units.append({
                    "pos": s_pos,
                    "shops": [s],
                    "orders": [o],
                    "is_region": False
                })

        for sr in sr_regions:
            process_shops_for_tasks(sr["members"])

        for s in solo_shops:
            process_shops_for_tasks([s])

        # Rider allocation with dispute resolution
        def _safe_dist(p1, p2):
            d = euclidean_km(p1, p2)
            return 0.0001 if d == 0.0 else d

        unassigned_units  = list(range(len(shop_units)))
        unassigned_riders = list(range(n_riders))
        rider_asgn = {}

        while unassigned_units and unassigned_riders:
            preferences = {}
            for u_idx in unassigned_units:
                unit_pos = shop_units[u_idx]["pos"]
                valid_riders = []
                for r in unassigned_riders:
                    r_pos = riders_xy[r]
                    if _safe_dist(unit_pos, r_pos) <= radius + 1e-9:
                        valid_riders.append(r)
                
                preferences[u_idx] = sorted(valid_riders, key=lambda r: _safe_dist(unit_pos, riders_xy[r]))

            claimed = defaultdict(list)
            for u_idx in unassigned_units:
                if preferences[u_idx]:
                    claimed[preferences[u_idx][0]].append(u_idx)

            if not claimed:
                break

            assigned_units_this_round  = set()
            assigned_riders_this_round = set()

            for rider, wanting in claimed.items():
                if len(wanting) == 1:
                    winner = wanting[0]
                else:
                    def worst_2nd(u_idx):
                        prefs = preferences[u_idx]
                        if len(prefs) >= 2:
                            return _safe_dist(shop_units[u_idx]["pos"], riders_xy[prefs[1]])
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

        delivered_set = set()
        for rider, info in rider_asgn.items():
            delivered_set.update(info["orders"])
            add_reward(1.0 * len(info["orders"]))
            if len(info["orders"]) >= 3:
                add_reward(0.2)

        delivered_local   = list(delivered_set)
        undelivered_local = [o for o in range(n_orders) if o not in delivered_set]

        add_reward(-0.5 * len(undelivered_local))

        assigned_rider_set = set(rider_asgn.keys())
        idle_riders = [r for r in range(n_riders) if r not in assigned_rider_set]
        add_reward(-0.2 * len(idle_riders))

        if drill_num == 1 and not undelivered_local:
            add_reward(0.5)
        if not idle_riders:
            add_reward(0.1)
        if drill_num > 1:
            add_reward(-0.1)

        succ_reg = sum(1 for r in or_regions if set(r["members"]).issubset(delivered_set))
        AGENT_MEMORY.setdefault("successful_region_deliveries", 0)
        AGENT_MEMORY.setdefault("total_regions_formed", 0)
        AGENT_MEMORY["successful_region_deliveries"] += succ_reg
        AGENT_MEMORY["total_regions_formed"] += len(or_regions)
        if AGENT_MEMORY["total_regions_formed"] > 0:
            AGENT_MEMORY["region_success_rate"] = (
                AGENT_MEMORY["successful_region_deliveries"] / AGENT_MEMORY["total_regions_formed"]
            )

        return (delivered_local, undelivered_local, rider_asgn, idle_riders, or_regions, sr_regions)

    except Exception:
        return ([], list(range(len(orders_xy))), {}, list(range(len(riders_xy))), [], [])


# ─────────────────────────────────────────────────────────────
# STEP 6: AGENT MEMORY UPDATE
# ─────────────────────────────────────────────────────────────
def update_agent_memory(difficulty, score):
    try:
        AGENT_MEMORY["total_runs"] += 1

        scores = AGENT_MEMORY.setdefault("last_10_scores", [])
        scores.append(score)
        if len(scores) > 10:
            scores.pop(0)

        dh = AGENT_MEMORY["difficulty_history"].setdefault(difficulty, {"runs": [], "avg_score": 0.0})
        dh.setdefault("runs", [])
        dh["runs"].append(score)
        if len(dh["runs"]) > 20:
            dh["runs"].pop(0)
        dh["avg_score"] = sum(dh["runs"]) / len(dh["runs"])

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