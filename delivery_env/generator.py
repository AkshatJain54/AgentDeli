import math
import random
import json
import os
from collections import defaultdict
from math import radians, sin, cos, sqrt, atan2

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
        AGENT_MEMORY.update(json.load(_f))
except Exception:
    try:
        _MEMORY_FILE = os.path.join(os.path.dirname(__file__), "..", "agent_memory.json")
        with open(_MEMORY_FILE, "r") as _f:
            AGENT_MEMORY.update(json.load(_f))
    except Exception:
        pass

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

def reset_rewards():
    REWARD_LOG["accumulated"] = 0.0
    REWARD_LOG["events"] = []

def add_reward(val):
    REWARD_LOG["accumulated"] += val

def get_city_km_bounds(city):
    return CITY_BOUNDS.get(city, (0.0, 10.0, 0.0, 10.0))

def generate_random_positions(n, city="Indore"):
    bounds = get_city_km_bounds(city)
    return [(random.uniform(bounds[0], bounds[1]), random.uniform(bounds[2], bounds[3])) for _ in range(n)]

def haversine(lat1, lon1, lat2, lon2):
    try:
        R = 6371
        dlat = radians(lat2-lat1)
        dlon = radians(lon2-lon1)
        a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
        a = max(0.0, min(1.0, a))
        return R * 2 * atan2(sqrt(a), sqrt(1-a))
    except Exception:
        return 0.0001
        
def euclidean_km(p1, p2):
    return haversine(p1[0], p1[1], p2[0], p2[1])

def build_regions(points_xy, radius_km):
    try:
        n = len(points_xy)
        adj = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(i+1, n):
                if haversine(points_xy[i][0], points_xy[i][1], points_xy[j][0], points_xy[j][1]) <= radius_km + 1e-9:
                    adj[i].append(j)
                    adj[j].append(i)
        
        visited = set()
        comps = []
        for i in range(n):
            if i not in visited:
                comp = []
                q = [i]
                visited.add(i)
                while q:
                    curr = q.pop(0)
                    comp.append(curr)
                    for nxt in adj[curr]:
                        if nxt not in visited:
                            visited.add(nxt)
                            q.append(nxt)
                comps.append(sorted(comp))
                
        candidates = [c for c in comps if len(c) >= 2]
        
        while True:
            has_overlap = False
            for i in range(len(candidates)):
                for j in range(i+1, len(candidates)):
                    c1 = candidates[i]
                    c2 = candidates[j]
                    if set(c1) & set(c2):
                        if len(c1) > len(c2):
                            candidates.pop(j)
                        elif len(c2) > len(c1):
                            candidates.pop(i)
                        else:
                            d1 = sum(haversine(points_xy[c1[x]][0], points_xy[c1[x]][1], points_xy[c1[y]][0], points_xy[c1[y]][1]) for x in range(len(c1)) for y in range(x+1, len(c1)))
                            d2 = sum(haversine(points_xy[c2[x]][0], points_xy[c2[x]][1], points_xy[c2[y]][0], points_xy[c2[y]][1]) for x in range(len(c2)) for y in range(x+1, len(c2)))
                            if d1 <= d2:
                                candidates.pop(j)
                            else:
                                candidates.pop(i)
                        has_overlap = True
                        break
                if has_overlap:
                    break
            if not has_overlap:
                break
                
        assigned = set()
        for r in candidates:
            assigned.update(r)
            
        standalone = [i for i in range(n) if i not in assigned]
        
        final_regions = []
        for c in candidates:
            cx = sum(points_xy[i][0] for i in c) / len(c)
            cy = sum(points_xy[i][1] for i in c) / len(c)
            final_regions.append({"cx": cx, "cy": cy, "radius": radius_km, "members": c})
            
        return final_regions, standalone
    except Exception:
        return [], list(range(len(points_xy)))

def build_order_regions(orders_xy, radius, o2s_map=None):
    return build_regions(orders_xy, radius)

def build_shop_regions(shops_xy, radius, o2s_map=None, or_regions=None):
    return build_regions(shops_xy, radius)

def resolve_order_regions(candidates_orders, order_positions, shops_positions, o2s_map, radius):
    return [], list(range(len(order_positions)))

def resolve_shop_regions(candidates_shops, shop_positions, o2s_map, order_region_map, radius):
    return [], list(range(len(shop_positions)))

def make_o2s_map(n_orders, n_shops):
    try:
        shops = list(range(n_shops))
        orders = list(range(n_orders))
        random.shuffle(shops)
        random.shuffle(orders)
        o2s_map = {}
        for i in range(n_shops):
            o2s_map[orders[i]] = shops[i]
        for i in range(n_shops, n_orders):
            o2s_map[orders[i]] = random.choice(shops)
        return o2s_map
    except Exception:
        return {o: 0 for o in range(n_orders)}

def invert_o2s(o2s_map, n_shops):
    s2o = defaultdict(list)
    for o, s in o2s_map.items():
        s2o[s].append(o)
    return dict(s2o)

def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    global SHARED_O2S_MAP, LAST_BREAKDOWN_STRING
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        
        o2s_map = make_o2s_map(n_orders, n_shops)
        SHARED_O2S_MAP = o2s_map

        or_regions, solo_orders = build_order_regions(orders_xy, 1.0, o2s_map)
        
        order_region_map = {}
        for i, reg in enumerate(or_regions):
            for m in reg.get("members", []):
                order_region_map[m] = f"reg_{i}"
        for o in solo_orders:
            order_region_map[o] = f"solo_{o}"
            
        sr_regions, solo_shops = build_shop_regions(shops_xy, 1.0, o2s_map, or_regions)
        
        absolute_riders = 0
        connection_counts = []
        
        for i, sr in enumerate(sr_regions):
            shops_in_sr = sr.get("members", [])
            destinations = set()
            for s in shops_in_sr:
                for o, shp in o2s_map.items():
                    if shp == s:
                        dest = order_region_map.get(o)
                        if dest:
                            destinations.add(dest)
                            
            if destinations:
                absolute_riders += len(destinations)
                connection_counts.append(f"SR({i})->{len(destinations)}d")
                
        for s in solo_shops:
            destinations = set()
            for o, shp in o2s_map.items():
                if shp == s:
                    dest = order_region_map.get(o)
                    if dest:
                        destinations.add(dest)
                        
            if destinations:
                absolute_riders += len(destinations)
                connection_counts.append(f"SoloS({s})->{len(destinations)}d")
                
        LAST_BREAKDOWN_STRING = f"Base Radius: 1.0 | Absolute Riders: {absolute_riders} | {len(or_regions)} OR, {len(sr_regions)} SR"
        
        return max(1, absolute_riders), or_regions, sr_regions, solo_orders, solo_shops
    except Exception as e:
        LAST_BREAKDOWN_STRING = f"Error: {e}"
        return 1, [], [], [], []

def decide_difficulty(n_riders, absolute_riders):
    try:
        user_r = float(n_riders)
        abs_r = float(max(1, absolute_riders))
        if user_r >= abs_r: return ("easy", 1.0)
        elif abs_r * 0.45 <= user_r < abs_r: return ("medium", 1.5)
        elif abs_r * 0.20 <= user_r < abs_r * 0.45: return ("hard", 2.0)
        else: return ("super_hard", 2.5)
    except Exception:
        return ("easy", 1.0)

def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        o2s_map = context.get("o2s_map", {})
        drill_num = context.get("drill_num", 1)
        n_orders, n_shops, n_riders = len(orders_xy), len(shops_xy), len(riders_xy)
        
        or_regions, solo_orders = build_order_regions(orders_xy, radius, o2s_map)
        order_region_map = {}
        for i, reg in enumerate(or_regions):
            for m in reg.get("members", []):
                order_region_map[m] = f"reg_{i}"
        for o in solo_orders:
            order_region_map[o] = f"solo_{o}"
            
        sr_regions, solo_shops = build_shop_regions(shops_xy, radius, o2s_map, or_regions)
        
        for r in or_regions:
            add_reward(0.5)
            if len(r.get("members", [])) > 2:
                add_reward(0.1 * (len(r["members"]) - 2))
        for r in sr_regions:
            add_reward(0.5)
            if len(r.get("members", [])) > 2:
                add_reward(0.1 * (len(r["members"]) - 2))

        add_reward(-0.1 * len(solo_orders))
        add_reward(-0.1 * len(solo_shops))
        
        shop_units = []
        for i, sr in enumerate(sr_regions):
            shops_in_sr = sr.get("members", [])
            dest_to_shops = defaultdict(list)
            dest_to_orders = defaultdict(list)
            for s in shops_in_sr:
                for o, shp in o2s_map.items():
                    if shp == s:
                        dest_id = order_region_map.get(o)
                        if dest_id:
                            dest_to_shops[dest_id].append(s)
                            dest_to_orders[dest_id].append(o)
            
            for dest_id, shps in dest_to_shops.items():
                uniq_shps = list(set(shps))
                cx = sum(shops_xy[s][0] for s in uniq_shps) / len(uniq_shps)
                cy = sum(shops_xy[s][1] for s in uniq_shps) / len(uniq_shps)
                shop_units.append({"pos": (cx, cy), "shops": uniq_shps, "orders": dest_to_orders[dest_id]})
                
        for s in solo_shops:
            dest_to_orders = defaultdict(list)
            for o, shp in o2s_map.items():
                if shp == s:
                    dest_id = order_region_map.get(o)
                    if dest_id:
                        dest_to_orders[dest_id].append(o)
                        
            for dest_id, ords in dest_to_orders.items():
                shop_units.append({"pos": shops_xy[s], "shops": [s], "orders": ords})

        unassigned_units = list(range(len(shop_units)))
        unassigned_riders = list(range(n_riders))
        rider_asgn = {}

        while unassigned_units and unassigned_riders:
            preferences = {}
            for u_idx in unassigned_units:
                unit_pos = shop_units[u_idx]["pos"]
                valid_r = []
                for r in unassigned_riders:
                    r_pos = riders_xy[r]
                    if haversine(unit_pos[0], unit_pos[1], r_pos[0], r_pos[1]) <= radius + 1e-9:
                        valid_r.append(r)
                preferences[u_idx] = sorted(valid_r, key=lambda r: haversine(unit_pos[0], unit_pos[1], riders_xy[r][0], riders_xy[r][1]))
                
            claimed = defaultdict(list)
            for u_idx in unassigned_units:
                if preferences[u_idx]:
                    claimed[preferences[u_idx][0]].append(u_idx)
                    
            if not claimed:
                break
                
            assigned_units = set()
            assigned_riders = set()
            
            for r, wanting in claimed.items():
                if len(wanting) == 1:
                    winner = wanting[0]
                else:
                    def worst_backup(idx):
                        prefs = preferences[idx]
                        if len(prefs) >= 2:
                            return haversine(shop_units[idx]["pos"][0], shop_units[idx]["pos"][1], riders_xy[prefs[1]][0], riders_xy[prefs[1]][1])
                        return float("inf")
                    winner = max(wanting, key=worst_backup)
                    
                rider_asgn[int(r)] = {"shops": shop_units[winner]["shops"], "orders": shop_units[winner]["orders"]}
                assigned_units.add(winner)
                assigned_riders.add(r)
                
            unassigned_units = [u for u in unassigned_units if u not in assigned_units]
            unassigned_riders = [rid for rid in unassigned_riders if rid not in assigned_riders]

        delivered_set = set()
        for r_idx, info in rider_asgn.items():
            delivered_set.update(info["orders"])
            add_reward(1.0 * len(info["orders"]))
            if len(info["orders"]) >= 3:
                add_reward(0.2)
            
        delivered_local = list(delivered_set)
        undelivered_local = [o for o in range(n_orders) if o not in delivered_set]
        idle_riders = [r for r in range(n_riders) if r not in rider_asgn]
        
        add_reward(-0.5 * len(undelivered_local))
        add_reward(-0.2 * len(idle_riders))

        if drill_num == 1 and not undelivered_local:
            add_reward(0.5)
        if not idle_riders:
            add_reward(0.1)
        if drill_num > 1:
            add_reward(-0.1)
            
        return delivered_local, undelivered_local, rider_asgn, idle_riders, or_regions, sr_regions
        
    except Exception:
        return [], list(range(len(orders_xy))), {}, list(range(len(riders_xy))), [], []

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