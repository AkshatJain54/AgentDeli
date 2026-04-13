import math
import random
import json
from collections import defaultdict, Counter

AGENT_MEMORY = {
    "total_runs": 0,
    "difficulty_history": {
        "easy":       {"runs":[], "avg_score":0.0, "threshold_pct":1.0},
        "medium":     {"runs":[], "avg_score":0.0,
                       "threshold_range":[0.45, 0.99]},
        "hard":       {"runs":[], "avg_score":0.0,
                       "threshold_range":[0.20, 0.45]},
        "super_hard": {"runs":[], "avg_score":0.0, "threshold_pct":0.20}
    },
    "region_success_rate": 0.0,
    "last_10_scores": [],
    "strategy": "normal",
    "radius_tolerance": 1.0,
    "improvement_count": 0,
    "regression_count": 0
}

try:
    with open("/app/agent_memory.json", "r") as _f:
        _loaded = json.load(_f)
        AGENT_MEMORY.update(_loaded)
except Exception:
    pass

_shop_to_orders = {}
_raw_reward = 0.0

CITY_DATA = {
    "Indore":    {"lat":22.7196,"lon":75.8577,
                  "lat_range":(22.60,22.84),"lon_range":(75.72,75.99)},
    "Mumbai":    {"lat":19.0760,"lon":72.8777,
                  "lat_range":(18.89,19.27),"lon_range":(72.77,72.99)},
    "Delhi":     {"lat":28.6139,"lon":77.2090,
                  "lat_range":(28.40,28.88),"lon_range":(76.84,77.35)},
    "Bengaluru": {"lat":12.9716,"lon":77.5946,
                  "lat_range":(12.83,13.14),"lon_range":(77.46,77.75)},
    "Chennai":   {"lat":13.0827,"lon":80.2707,
                  "lat_range":(12.91,13.23),"lon_range":(80.17,80.33)},
    "Hyderabad": {"lat":17.3850,"lon":78.4867,
                  "lat_range":(17.25,17.55),"lon_range":(78.35,78.63)},
    "Kolkata":   {"lat":22.5726,"lon":88.3639,
                  "lat_range":(22.45,22.70),"lon_range":(88.27,88.47)},
}

def get_city_km_bounds(city):
    try:
        dat = CITY_DATA.get(city, CITY_DATA["Indore"])
        lat_min, lat_max = dat["lat_range"]
        lon_min, lon_max = dat["lon_range"]
        lat_center = dat["lat"]
        height_km = (lat_max - lat_min) * 110.574
        width_km = (lon_max - lon_min) * 111.32 * math.cos(math.radians(lat_center))
        return {"width": width_km, "height": height_km}
    except Exception:
        return {"width": 30.0, "height": 25.0}

def generate_random_positions(n, city):
    try:
        dat = CITY_DATA.get(city, CITY_DATA["Indore"])
        min_lat, max_lat = dat["lat_range"]
        min_lon, max_lon = dat["lon_range"]
        return [(random.uniform(min_lat, max_lat), random.uniform(min_lon, max_lon)) for _ in range(n)]
    except Exception:
        dat = CITY_DATA["Indore"]
        return [(random.uniform(dat["lat_range"][0], dat["lat_range"][1]), 
                 random.uniform(dat["lon_range"][0], dat["lon_range"][1])) for _ in range(n)]

def euclidean_km(p1, p2):
    try:
        if p1 == p2:
            return 0.0001
        dist = math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
        return dist if dist > 0 else 0.0001
    except Exception:
        return 0.0001

def assign_shops_to_orders(n_orders, n_shops):
    try:
        if n_shops <= 0: return {}
        if n_orders <= 0: return {i: [] for i in range(n_shops)}
        stoo = {i: [] for i in range(n_shops)}
        orders = list(range(n_orders))
        random.shuffle(orders)
        
        assigned = min(n_orders, n_shops)
        for i in range(assigned):
            stoo[i].append(orders[i])
            
        for o in orders[assigned:]:
            s = random.randint(0, n_shops - 1)
            stoo[s].append(o)
            
        return stoo
    except Exception:
        return {0: list(range(n_orders))}

def build_circular_regions(points_xy, radius, min_members=2):
    try:
        n = len(points_xy)
        candidates = []
        if n < min_members: return candidates
        
        target_rad = radius * AGENT_MEMORY.get("radius_tolerance", 1.0)
        seen = set()
        
        for i in range(n):
            for j in range(i+1, n):
                if euclidean_km(points_xy[i], points_xy[j]) <= 2 * target_rad:
                    p1 = points_xy[i]
                    p2 = points_xy[j]
                    centers = [
                        p1, p2,
                        ((p1[0]+p2[0])/2.0, (p1[1]+p2[1])/2.0),
                        (p1[0]*0.75 + p2[0]*0.25, p1[1]*0.75 + p2[1]*0.25),
                        (p1[0]*0.25 + p2[0]*0.75, p1[1]*0.25 + p2[1]*0.75)
                    ]
                    for c in centers:
                        members = [k for k in range(n) if euclidean_km(points_xy[k], c) <= target_rad]
                        if len(members) >= min_members:
                            mset = frozenset(members)
                            if mset not in seen:
                                seen.add(mset)
                                cx = sum(points_xy[m][0] for m in members) / max(1, len(members))
                                cy = sum(points_xy[m][1] for m in members) / max(1, len(members))
                                
                                p_sum = sum(euclidean_km(points_xy[m1], points_xy[m2]) for m1 in members for m2 in members if m1 < m2)
                                
                                candidates.append({
                                    "cx": cx, "cy": cy,
                                    "radius": target_rad,
                                    "members": members,
                                    "pairwise_dist": p_sum
                                })
        return candidates
    except Exception:
        return []

def select_regions(candidates, n_points):
    try:
        try:
            candidates_sorted = sorted(candidates, key=lambda c: (
                0 if c.get("has_match", False) else 1,
                c.get("match_sr_dist", float('inf')) if c.get("has_match", False) else float('inf'),
                -len(c["members"]),
                c.get("pairwise_dist", 0)
            ))
        except Exception:
            candidates_sorted = sorted(candidates, key=lambda c: len(c["members"]), reverse=True)
            
        selected = []
        assigned = set()
        for cand in candidates_sorted:
            if not set(cand["members"]) & assigned:
                selected.append(cand)
                assigned.update(cand["members"])
        solo = [i for i in range(n_points) if i not in assigned]
        return selected, solo
    except Exception:
        return [], list(range(n_points))

def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    try:
        global _shop_to_orders
        n_orders = max(1, len(orders_xy))
        n_shops = max(1, len(shops_xy))
        
        _shop_to_orders = assign_shops_to_orders(len(orders_xy), len(shops_xy))
        order_to_shop = {}
        for s, ords in _shop_to_orders.items():
            for o in ords:
                order_to_shop[o] = s
                
        or_cands = build_circular_regions(orders_xy, 1.0)
        sr_cands = build_circular_regions(shops_xy, 1.0)
        
        valid_or = []
        for cand in or_cands:
            cand["has_match"] = False
            cand["match_sr_dist"] = float('inf')
            shops_serving = set(order_to_shop.get(o, -1) for o in cand["members"])
            for sr in sr_cands:
                if set(sr["members"]).intersection(shops_serving):
                    cand["has_match"] = True
                    dist = euclidean_km((sr["cx"], sr["cy"]), (cand["cx"], cand["cy"]))
                    if dist < cand["match_sr_dist"]:
                        cand["match_sr_dist"] = dist
                        
        final_or, solo_orders = select_regions(or_cands, len(orders_xy))
        order_to_or_idx = {o: i for i, reg in enumerate(final_or) for o in reg["members"]}
        
        valid_sr = []
        for cand in sr_cands:
            shops = cand["members"]
            orders_served = []
            for s in shops:
                orders_served.extend(_shop_to_orders.get(s, []))
                
            or_indices = set(order_to_or_idx.get(o, -1) for o in orders_served)
            if len(or_indices) == 1 or len(or_indices) == 0:
                eff = len(shops) - 1
                if eff > 0:
                    cand["efficiency"] = eff
                    valid_sr.append(cand)
                    
        valid_sr.sort(key=lambda c: c.get("efficiency", 0), reverse=True)
        final_sr = []
        assigned_shops = set()
        for cand in valid_sr:
            if not set(cand["members"]) & assigned_shops:
                final_sr.append(cand)
                assigned_shops.update(cand["members"])
                
        solo_shops = [s for s in range(len(shops_xy)) if s not in assigned_shops]
        
        abs_riders = 0
        
        for sr in final_sr:
            orders_served = []
            for s in sr["members"]:
                orders_served.extend(_shop_to_orders.get(s, []))
            
            dest = set()
            for o in orders_served:
                dest.add(order_to_or_idx.get(o, -1))
            abs_riders += sum(1 for d in dest if d >= 0)
            
            for o in orders_served:
                if order_to_or_idx.get(o, -1) == -1:
                    abs_riders += 1
                    
        for s in solo_shops:
            orders_served = _shop_to_orders.get(s, [])
            dest = set()
            for o in orders_served:
                dest.add(order_to_or_idx.get(o, -1))
            abs_riders += sum(1 for d in dest if d >= 0)
            
            for o in orders_served:
                if order_to_or_idx.get(o, -1) == -1:
                    abs_riders += 1
                    
        return max(abs_riders, 1), final_or, final_sr, solo_orders, solo_shops
    except Exception:
        return 1, [], [], list(range(len(orders_xy))), list(range(len(shops_xy)))

def decide_difficulty(n_riders, abs_riders):
    try:
        ratio = n_riders / max(abs_riders, 1)
        easy_t = AGENT_MEMORY["difficulty_history"]["easy"]["threshold_pct"]
        med_lo, med_hi = AGENT_MEMORY["difficulty_history"]["medium"]["threshold_range"]
        hard_lo, hard_hi = AGENT_MEMORY["difficulty_history"]["hard"]["threshold_range"]
        
        if ratio >= easy_t:    return ("easy", 1.0)
        elif ratio >= med_lo:  return ("medium", 1.5)
        elif ratio >= hard_lo: return ("hard", 2.0)
        else:                  return ("super_hard", 2.5)
    except Exception:
        return ("easy", 1.0)

def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        global _shop_to_orders, _raw_reward
        
        shop_to_orders = context.get("shop_to_orders")
        if not shop_to_orders:
            if _shop_to_orders:
                shop_to_orders = _shop_to_orders
            else:
                shop_to_orders = assign_shops_to_orders(len(orders_xy), len(shops_xy))
                
        order_to_shop = {}
        for s, ords in shop_to_orders.items():
            for o in ords:
                order_to_shop[o] = s
                
        or_cands = build_circular_regions(orders_xy, radius)
        sr_cands = build_circular_regions(shops_xy, radius)
        
        for cand in or_cands:
            cand["has_match"] = False
            cand["match_sr_dist"] = float('inf')
            shops_serving = set(order_to_shop.get(o, -1) for o in cand["members"])
            for sr in sr_cands:
                if set(sr["members"]).intersection(shops_serving):
                    cand["has_match"] = True
                    dist = euclidean_km((sr["cx"], sr["cy"]), (cand["cx"], cand["cy"]))
                    if dist < cand["match_sr_dist"]:
                        cand["match_sr_dist"] = dist
                        
        or_regions, solo_orders = select_regions(or_cands, len(orders_xy))
        
        valid_sr = []
        order_to_or_idx = {}
        for i, reg in enumerate(or_regions):
            for o in reg["members"]:
                order_to_or_idx[o] = i
                
        for cand in sr_cands:
            orders_served = []
            for s in cand["members"]:
                orders_served.extend(shop_to_orders.get(s, []))
            or_indices = set(order_to_or_idx.get(o, -1) for o in orders_served)
            if len(or_indices) == 1 or len(or_indices) == 0:
                valid_sr.append(cand)
                
        sr_regions, solo_shops = select_regions(valid_sr, len(shops_xy))
        
        shop_units = []
        for sr in sr_regions:
            orders_served = []
            for s in sr["members"]:
                orders_served.extend(shop_to_orders.get(s, []))
            shop_units.append({
                "pos": (sr["cx"], sr["cy"]),
                "shops": sr["members"],
                "orders": orders_served
            })
            
        for s in solo_shops:
            shop_units.append({
                "pos": shops_xy[s],
                "shops": [s],
                "orders": shop_to_orders.get(s, [])
            })
            
        unassigned_units = shop_units
        unassigned_riders = list(range(len(riders_xy)))
        rider_asgn = {}
        
        while unassigned_units and unassigned_riders:
            preferences = {}
            for u_idx, unit in enumerate(unassigned_units):
                sorted_riders = sorted(unassigned_riders, key=lambda r: euclidean_km(unit["pos"], riders_xy[r]))
                preferences[u_idx] = sorted_riders
                
            claimed = defaultdict(list)
            for u_idx in range(len(unassigned_units)):
                if preferences[u_idx]:
                    claimed[preferences[u_idx][0]].append(u_idx)
                    
            assigned_this_round = set()
            for rider, wanting in claimed.items():
                if len(wanting) == 1:
                    u_idx = wanting[0]
                    u = unassigned_units[u_idx]
                    rider_asgn[rider] = {"shops": u["shops"], "orders": u["orders"]}
                    assigned_this_round.add(u_idx)
                    unassigned_riders.remove(rider)
                else:
                    def worst_2nd(u_idx):
                        prefs = preferences[u_idx]
                        if len(prefs) >= 2:
                            return euclidean_km(unassigned_units[u_idx]["pos"], riders_xy[prefs[1]])
                        return float("inf")
                    winner = max(wanting, key=worst_2nd)
                    u = unassigned_units[winner]
                    rider_asgn[rider] = {"shops": u["shops"], "orders": u["orders"]}
                    assigned_this_round.add(winner)
                    unassigned_riders.remove(rider)
                    
            for u_idx in sorted(assigned_this_round, reverse=True):
                unassigned_units.pop(u_idx)
                
        delivered_set = set()
        for idx, info in rider_asgn.items():
            delivered_set.update(info["orders"])
            
        delivered = list(delivered_set)
        undelivered = [o for o in range(len(orders_xy)) if o not in delivered_set]
        idle_riders = [r for r in range(len(riders_xy)) if r not in rider_asgn]
        
        _raw_reward += len(delivered) * 1.0
        _raw_reward -= len(undelivered) * 0.5
        _raw_reward -= len(idle_riders) * 0.2 * len(or_regions)
        
        return delivered, undelivered, rider_asgn, idle_riders, or_regions, sr_regions
    except Exception:
        return [], list(range(len(orders_xy))), {}, list(range(len(riders_xy))), [], []

def update_agent_memory(difficulty, score):
    try:
        AGENT_MEMORY["total_runs"] += 1
        AGENT_MEMORY["last_10_scores"].append(score)
        if len(AGENT_MEMORY["last_10_scores"]) > 10:
            AGENT_MEMORY["last_10_scores"].pop(0)
            
        dh = AGENT_MEMORY["difficulty_history"].get(difficulty)
        if dh:
            dh["runs"].append(score)
            if len(dh["runs"]) > 20:
                dh["runs"].pop(0)
            avg = sum(dh["runs"]) / max(1, len(dh["runs"]))
            dh["avg_score"] = avg
            
            if len(dh["runs"]) >= 5:
                if difficulty == "easy":
                    t = dh.get("threshold_pct", 1.0)
                    if avg > 0.88: dh["threshold_pct"] = min(1.5, t + 0.05)
                    if avg < 0.60: dh["threshold_pct"] = max(0.8, t - 0.05)
                elif difficulty == "medium":
                    rng = dh.get("threshold_range", [0.45, 0.99])
                    if avg > 0.85: dh["threshold_range"][0] = min(rng[0] + 0.03, 0.70)
                    if avg < 0.50: dh["threshold_range"][0] = max(rng[0] - 0.03, 0.10)
                    
        if len(AGENT_MEMORY["last_10_scores"]) >= 2:
            prev_avg = sum(AGENT_MEMORY["last_10_scores"][:-1]) / (len(AGENT_MEMORY["last_10_scores"]) - 1)
            if score > prev_avg:
                AGENT_MEMORY["improvement_count"] += 1
            else:
                AGENT_MEMORY["regression_count"] += 1
                
        rsr = AGENT_MEMORY["region_success_rate"]
        if rsr < 0.5:
            AGENT_MEMORY["strategy"] = "conservative"
            AGENT_MEMORY["radius_tolerance"] = 0.9
        elif rsr > 0.85:
            AGENT_MEMORY["strategy"] = "aggressive"
            AGENT_MEMORY["radius_tolerance"] = 1.1
        else:
            AGENT_MEMORY["strategy"] = "normal"
            AGENT_MEMORY["radius_tolerance"] = 1.0
            
        with open("/app/agent_memory.json", "w") as f:
            json.dump(AGENT_MEMORY, f)
    except Exception:
        pass