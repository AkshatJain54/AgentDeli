"""
generator.py - Correct Region Building & Agent Logic
"""
import math
import random
import json
import os

AGENT_MEMORY = {
    "total_runs": 0,
    "difficulty_history": {
        "easy":       {"runs": [], "avg_score": 0.0, "threshold_pct": 1.0},
        "medium":     {"runs": [], "avg_score": 0.0, "threshold_range": [0.45, 0.99]},
        "hard":       {"runs": [], "avg_score": 0.0, "threshold_range": [0.20, 0.45]},
        "super_hard": {"runs": [], "avg_score": 0.0, "threshold_pct": 0.20}
    },
    "region_success_rate": 0.0,
    "avg_absolute_riders_accuracy": 0.0,
    "learning_rate": 0.05,
    "reward_history": [],
    "regression_count": 0,
    "improvement_count": 0,
    "last_10_scores": [],
    "strategy": "normal"
}

try:
    with open("/app/agent_memory.json", "r") as f:
        loaded = json.load(f)
        AGENT_MEMORY.update(loaded)
except Exception:
    try:
        MEMORY_FILE = os.path.join(os.path.dirname(__file__), "..", "agent_memory.json")
        with open(MEMORY_FILE, "r") as f:
            loaded = json.load(f)
            AGENT_MEMORY.update(loaded)
    except Exception:
        pass

CITY_BOUNDS = {
    "Indore":    (22.60, 22.85, 75.75, 76.05),
    "Mumbai":    (18.85, 19.30, 72.75, 73.05),
    "Delhi":     (28.40, 28.90, 76.80, 77.40),
    "Bengaluru": (12.82, 13.18, 77.45, 77.75),
    "Chennai":   (12.90, 13.20, 80.15, 80.35),
    "Hyderabad": (17.25, 17.55, 78.35, 78.65),
    "Kolkata":   (22.40, 22.70, 88.25, 88.55),
}

REWARD_LOG = {
    "accumulated": 0.0,
    "events": []
}

SHARED_O2S_MAP = None
LAST_BREAKDOWN_STRING = ""

def reset_rewards():
    REWARD_LOG["accumulated"] = 0.0
    REWARD_LOG["events"] = []
    
def add_reward(val):
    REWARD_LOG["accumulated"] += val

def euclidean_km(p1, p2):
    if p1 == p2:
        return 0.0
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def build_circular_regions(points_xy, radius, min_members=2):
    try:
        n = len(points_xy)
        candidates = []
        seen_members = set()
        for i in range(n):
            for j in range(i+1, n):
                if euclidean_km(points_xy[i], points_xy[j]) <= 2 * radius:
                    p1, p2 = points_xy[i], points_xy[j]
                    centers = [
                        p1, p2, 
                        ((p1[0]+p2[0])/2.0, (p1[1]+p2[1])/2.0),
                        (0.25*p1[0] + 0.75*p2[0], 0.25*p1[1] + 0.75*p2[1]),
                        (0.75*p1[0] + 0.25*p2[0], 0.75*p1[1] + 0.25*p2[1])
                    ]
                    for cx, cy in centers:
                        members = []
                        for k in range(n):
                            if euclidean_km((cx, cy), points_xy[k]) <= radius + 1e-9:
                                members.append(k)
                        if len(members) >= min_members:
                            m_tuple = tuple(sorted(members))
                            if m_tuple not in seen_members:
                                seen_members.add(m_tuple)
                                candidates.append({"cx": cx, "cy": cy, "radius": radius, "members": sorted(members)})
        return candidates
    except Exception:
        return []

def resolve_order_regions(candidates_orders, order_positions, shops_positions, o2s_map, radius):
    for c in candidates_orders:
        m = c["members"]
        c["internal_dist"] = sum(euclidean_km(order_positions[m[x]], order_positions[m[y]]) 
                                  for x in range(len(m)) for y in range(x+1, len(m)))
        c["shop_heuristic_score"] = 0
        c_shops = list(set(o2s_map[o] for o in m if o in o2s_map))
        if len(c_shops) >= 2:
            total_orders = sum(len([o for o, s in o2s_map.items() if s == cs]) for cs in c_shops)
            c["shop_heuristic_score"] = total_orders

    candidates_orders.sort(key=lambda c: (-len(c["members"]), -c["shop_heuristic_score"], c["internal_dist"]))

    kept_regions = []
    assigned_orders = set()
    for c in candidates_orders:
        if any(m in assigned_orders for m in c["members"]):
            continue
        kept_regions.append(c)
        assigned_orders.update(c["members"])

    solo_orders = [i for i in range(len(order_positions)) if i not in assigned_orders]
    return kept_regions, solo_orders

def resolve_shop_regions(candidates_shops, shop_positions, o2s_map, order_region_map, radius):
    valid_candidates = []
    for c in candidates_shops:
        shops_in_cand = c["members"]
        orders_served = set()
        for s in shops_in_cand:
            orders_served.update([o for o, shp in o2s_map.items() if shp == s])
            
        region_ids = set()
        solos = 0
        for o in orders_served:
            if o in order_region_map:
                region_ids.add(order_region_map[o])
            else:
                solos += 1
                
        is_valid = False
        if len(region_ids) == 1 and solos == 0:
            is_valid = True
        elif len(region_ids) == 0:
            is_valid = True
            
        if is_valid:
            c["orders_served_count"] = len(orders_served)
            m = c["members"]
            c["internal_dist"] = sum(euclidean_km(shop_positions[m[x]], shop_positions[m[y]]) 
                                     for x in range(len(m)) for y in range(x+1, len(m)))
            valid_candidates.append(c)

    valid_candidates.sort(key=lambda c: (-len(c["members"]), -c["orders_served_count"], c["internal_dist"]))

    kept_regions = []
    assigned_shops = set()
    for c in valid_candidates:
        if any(m in assigned_shops for m in c["members"]):
            continue
        kept_regions.append(c)
        assigned_shops.update(c["members"])

    solo_shops = [i for i in range(len(shop_positions)) if i not in assigned_shops]
    return kept_regions, solo_shops

def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    global SHARED_O2S_MAP
    global LAST_BREAKDOWN_STRING
    try:
        n_orders, n_shops = len(orders_xy), len(shops_xy)
        
        if SHARED_O2S_MAP is not None and len(SHARED_O2S_MAP) == n_orders:
            o2s_map = SHARED_O2S_MAP
        else:
            o2s_map = {}
            unassigned = list(range(n_orders))
            random.shuffle(unassigned)
            for s in range(n_shops):
                if unassigned:
                    o2s_map[unassigned.pop()] = s
            for o in unassigned:
                o2s_map[o] = random.randint(0, n_shops - 1)
                
        cands_or = build_circular_regions(orders_xy, radius, min_members=2)
        or_regions, solo_orders = resolve_order_regions(cands_or, orders_xy, shops_xy, o2s_map, radius)
        
        order_region_map = {}
        for idx, r in enumerate(or_regions):
            for o in r["members"]: 
                order_region_map[o] = idx
                
        cands_sr = build_circular_regions(shops_xy, radius, min_members=2)
        sr_regions, solo_shops = resolve_shop_regions(cands_sr, shops_xy, o2s_map, order_region_map, radius)
        
        abs_riders = 0
        breakdown_parts = []
        
        for s_reg_id, sr in enumerate(sr_regions):
            orders_served = set()
            for s in sr["members"]:
                orders_served.update([o for o, shp in o2s_map.items() if shp == s])
            
            regions_hit = set()
            solos_hit = []
            for o in orders_served:
                if o in order_region_map:
                    regions_hit.add(order_region_map[o])
                else:
                    solos_hit.append(o)
                    
            if regions_hit:
                abs_riders += 1
                r_id = list(regions_hit)[0]
                breakdown_parts.append(f"SR({','.join(map(str, sr['members']))})\u2192OR({','.join(map(str, or_regions[r_id]['members']))})")
            elif solos_hit:
                abs_riders += len(solos_hit)
                for o in solos_hit:
                    breakdown_parts.append(f"SR({','.join(map(str, sr['members']))})\u2192Order{o}")
                    
        for s in solo_shops:
            orders_served = [o for o, shp in o2s_map.items() if shp == s]
            regions_hit = set()
            solos_hit = []
            for o in orders_served:
                if o in order_region_map:
                    regions_hit.add(order_region_map[o])
                else:
                    solos_hit.append(o)
                    
            for r_id in regions_hit:
                abs_riders += 1
                breakdown_parts.append(f"Shop{s}\u2192OR({','.join(map(str, or_regions[r_id]['members']))})")
                
            for o in solos_hit:
                abs_riders += 1
                breakdown_parts.append(f"Shop{s}\u2192Order{o}")
                
        abs_riders = max(1, abs_riders)
        LAST_BREAKDOWN_STRING = f"{abs_riders} connections: " + " | ".join(breakdown_parts)
                
        return abs_riders, or_regions, sr_regions, solo_orders, solo_shops
    except Exception as e:
        LAST_BREAKDOWN_STRING = f"Error: {str(e)}"
        return 1, [], [], [], []

def decide_difficulty(n_riders, absolute_riders):
    try:
        if absolute_riders <= 0: return ("easy", 1.0)
        ratio = n_riders / absolute_riders
        dh = AGENT_MEMORY.get("difficulty_history", {})
        e_th = dh.get("easy", {}).get("threshold_pct", 1.0)
        m_low, m_high = dh.get("medium", {}).get("threshold_range", [0.45, 0.99])
        h_low, h_high = dh.get("hard", {}).get("threshold_range", [0.20, 0.45])
        
        if ratio >= e_th: return ("easy", 1.0)
        elif ratio >= m_low: return ("medium", 1.5)
        elif ratio >= h_low: return ("hard", 2.0)
        else: return ("super_hard", 2.5)
    except Exception:
        return ("easy", 1.0)

def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        o2s_map = context.get("o2s_map", {})
        drill_num = context.get("drill_num", 1)
        
        cands_or = build_circular_regions(orders_xy, radius, min_members=2)
        or_regions, solo_orders = resolve_order_regions(cands_or, orders_xy, shops_xy, o2s_map, radius)
        
        order_region_map = {}
        for idx, r in enumerate(or_regions):
            for o in r["members"]: 
                order_region_map[o] = idx
                
        cands_sr = build_circular_regions(shops_xy, radius, min_members=2)
        sr_regions, solo_shops = resolve_shop_regions(cands_sr, shops_xy, o2s_map, order_region_map, radius)
        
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
        
        tasks = []
        for sr in sr_regions:
            orders_served = set()
            for s in sr["members"]:
                orders_served.update([o for o, shp in o2s_map.items() if shp == s])
                
            regions_hit = set()
            solos_hit = []
            for o in orders_served:
                if o in order_region_map:
                    regions_hit.add(order_region_map[o])
                else:
                    solos_hit.append(o)
                    
            if regions_hit:
                for r_id in regions_hit:
                    tasks.append({
                        "shops": sr["members"], 
                        "orders": [o for o in orders_served if order_region_map.get(o) == r_id],
                        "cx": sr["cx"], "cy": sr["cy"]
                    })
            if solos_hit:
                for o in solos_hit:
                    tasks.append({
                        "shops": sr["members"], 
                        "orders": [o],
                        "cx": sr["cx"], "cy": sr["cy"]
                    })
                    
        for s in solo_shops:
            s_pos = shops_xy[s] if s < len(shops_xy) else (0,0)
            orders_served = [o for o, shp in o2s_map.items() if shp == s]
            regions_hit = set()
            solos_hit = []
            for o in orders_served:
                if o in order_region_map:
                    regions_hit.add(order_region_map[o])
                else:
                    solos_hit.append(o)
                    
            for r_id in regions_hit:
                tasks.append({
                    "shops": [s], 
                    "orders": [o for o in orders_served if order_region_map.get(o) == r_id],
                    "cx": s_pos[0], "cy": s_pos[1]
                })
                
            for o in solos_hit:
                tasks.append({
                    "shops": [s], 
                    "orders": [o],
                    "cx": s_pos[0], "cy": s_pos[1]
                })

        tasks.sort(key=lambda t: (-len(t["orders"])))
        
        available_riders = list(range(len(riders_xy)))
        rider_assignments = {}
        
        for edge in tasks:
            if not available_riders:
                break
            dists = [(euclidean_km((edge["cx"], edge["cy"]), riders_xy[r]), r)
                     for r in available_riders]
            if dists:
                dists.sort(key=lambda x: x[0])
                chosen = dists[0][1]
                available_riders.remove(chosen)
                rider_assignments[int(chosen)] = {
                    "shops": edge["shops"], "orders": edge["orders"], "dist": dists[0][0]
                }
                
        delivered = []
        for r, info in rider_assignments.items():
            delivered.extend(info["orders"])
            add_reward(1.0 * len(info["orders"]))
            if len(info["orders"]) >= 3:
                add_reward(0.2)
                
        undelivered = [i for i in range(len(orders_xy)) if i not in delivered]
        add_reward(-0.5 * len(undelivered))
        
        idle_riders = available_riders
        add_reward(-0.2 * len(idle_riders))
        
        if drill_num == 1 and not undelivered:
            add_reward(0.5)
        if not idle_riders:
            add_reward(0.1)
            
        succ_reg = sum(1 for r in or_regions if set(r["members"]).issubset(set(delivered)))
        
        if "successful_region_deliveries" not in AGENT_MEMORY:
            AGENT_MEMORY["successful_region_deliveries"] = 0
        if "total_regions_formed" not in AGENT_MEMORY:
            AGENT_MEMORY["total_regions_formed"] = 0
            
        AGENT_MEMORY["successful_region_deliveries"] += succ_reg
        AGENT_MEMORY["total_regions_formed"] += len(or_regions)
        if AGENT_MEMORY["total_regions_formed"] > 0:
            AGENT_MEMORY["region_success_rate"] = AGENT_MEMORY["successful_region_deliveries"] / AGENT_MEMORY["total_regions_formed"]
        
        return delivered, undelivered, rider_assignments, idle_riders, or_regions, sr_regions
    except Exception as e:
        return [], list(range(len(orders_xy))), {}, list(range(len(riders_xy))), [], []

def update_agent_memory(difficulty, score):
    try:
        AGENT_MEMORY["total_runs"] += 1
        
        if "last_10_scores" not in AGENT_MEMORY:
            AGENT_MEMORY["last_10_scores"] = []
        AGENT_MEMORY["last_10_scores"].append(score)
        if len(AGENT_MEMORY["last_10_scores"]) > 10:
            AGENT_MEMORY["last_10_scores"].pop(0)
        
        dh = AGENT_MEMORY["difficulty_history"][difficulty]
        if "runs" not in dh: dh["runs"] = []
        dh["runs"].append(score)
        if len(dh["runs"]) > 20:
            dh["runs"].pop(0)
        dh["avg_score"] = sum(dh["runs"]) / len(dh["runs"])
        
        if len(dh["runs"]) >= 5:
            avg = dh["avg_score"]
            if difficulty == "easy":
                if avg > 0.88:
                    dh["threshold_pct"] = min(1.3, dh["threshold_pct"] + 0.05)
                elif avg < 0.60:
                    dh["threshold_pct"] = max(0.8, dh["threshold_pct"] - 0.05)
            elif difficulty == "medium":
                lo, hi = dh["threshold_range"]
                if avg > 0.85:
                    dh["threshold_range"] = [min(lo+0.03, 0.70), min(hi+0.03, 0.99)]
                elif avg < 0.50:
                    dh["threshold_range"] = [max(lo-0.03, 0.10), max(hi-0.03, 0.60)]
        
        if len(AGENT_MEMORY["last_10_scores"]) >= 2:
            prev_avg = sum(AGENT_MEMORY["last_10_scores"][:-1]) / (len(AGENT_MEMORY["last_10_scores"]) - 1)
            if score > prev_avg:
                AGENT_MEMORY["improvement_count"] += 1
            else:
                AGENT_MEMORY["regression_count"] += 1
        
        try:
            with open("/app/agent_memory.json", "w") as f:
                json.dump(AGENT_MEMORY, f)
        except Exception:
            try:
                MEMORY_FILE = os.path.join(os.path.dirname(__file__), "..", "agent_memory.json")
                with open(MEMORY_FILE, "w") as f:
                    json.dump(AGENT_MEMORY, f)
            except Exception:
                pass
    except Exception:
        pass