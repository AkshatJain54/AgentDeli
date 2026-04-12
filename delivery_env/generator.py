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

def reset_rewards():
    REWARD_LOG["accumulated"] = 0.0
    REWARD_LOG["events"] = []
    
def add_reward(val):
    REWARD_LOG["accumulated"] += val

def euclidean_km(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def get_candidate_centers(p1, p2):
    centers = [(p1[0], p1[1]), (p2[0], p2[1])]
    centers.append(((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0))
    centers.append((p1[0] + 0.25*(p2[0]-p1[0]), p1[1] + 0.25*(p2[1]-p1[1])))
    centers.append((p1[0] + 0.75*(p2[0]-p1[0]), p1[1] + 0.75*(p2[1]-p1[1])))
    return centers

def resolve_candidates(candidates, n_items, lenient=False):
    final_regions = []
    assigned = set()
    conflicts = 0
    for c in candidates:
        members_set = set(c["members"])
        overlap = members_set.intersection(assigned)
        if not overlap:
            final_regions.append(c)
            assigned.update(members_set)
        elif lenient:
            remaining = members_set - assigned
            if len(remaining) >= 2:
                c["members"] = sorted(list(remaining))
                final_regions.append(c)
                assigned.update(remaining)
            else:
                conflicts += 1
        else:
            conflicts += 1
                
    solo = [i for i in range(n_items) if i not in assigned]
    return final_regions, solo, conflicts

def build_edges(order_regions, solo_orders, shop_regions, solo_shops, s2o, order_to_region_map, shop_positions):
    edges = []
    
    for sr in shop_regions:
        orders_served = set()
        for s in sr["members"]:
            orders_served.update(s2o.get(s, []))
            
        region_ids = set()
        for o in orders_served:
            if o in order_to_region_map:
                region_ids.add(order_to_region_map[o])
                
        is_all_one_region = False
        if len(region_ids) == 1:
            has_solo = any(o not in order_to_region_map for o in orders_served)
            if not has_solo:
                is_all_one_region = True
                
        if is_all_one_region:
            edges.append({
                "type": "RuleA",
                "shops": sr["members"],
                "orders": list(orders_served),
                "cx": sr["cx"], "cy": sr["cy"]
            })
        else:
            for o in orders_served:
                edges.append({
                    "type": "RuleB",
                    "shops": sr["members"],
                    "orders": [o],
                    "cx": sr["cx"], "cy": sr["cy"]
                })
                
    for s in solo_shops:
        orders_served = s2o.get(s, [])
        grouped_by_region = {}
        solos = []
        for o in orders_served:
            if o in order_to_region_map:
                grouped_by_region.setdefault(order_to_region_map[o], []).append(o)
            else:
                solos.append(o)
                
        cx, cy = shop_positions[s] if s < len(shop_positions) else (0,0)
        for r_id, ords in grouped_by_region.items():
            edges.append({"type": "RuleC", "shops": [s], "orders": ords, "cx": cx, "cy": cy})
            
        for o in solos:
            edges.append({"type": "RuleD", "shops": [s], "orders": [o], "cx": cx, "cy": cy})
            
    return edges

def build_all_regions(order_positions, shop_positions, radius, o2s_map):
    success_rate = AGENT_MEMORY.get("region_success_rate", 0.0)
    lenient = False
    if AGENT_MEMORY.get("total_runs", 0) >= 10 and success_rate < 0.70:
        lenient = True
        
    n_orders = len(order_positions)
    n_shops = len(shop_positions)
    
    order_candidates = []
    for i in range(n_orders):
        for j in range(i+1, n_orders):
            if euclidean_km(order_positions[i], order_positions[j]) <= 2.0 * radius:
                centers = get_candidate_centers(order_positions[i], order_positions[j])
                best_cand = None
                best_count = 0
                for cx, cy in centers:
                    members = []
                    for k in range(n_orders):
                        if euclidean_km((cx, cy), order_positions[k]) <= radius:
                            members.append(k)
                    count = len(members)
                    if count >= 2:
                        if count > best_count:
                            best_count = count
                            best_cand = {"cx": cx, "cy": cy, "members": sorted(members)}
                if best_cand:
                    order_candidates.append(best_cand)
                    
    for c in order_candidates:
        m = c["members"]
        c["internal_dist"] = sum(euclidean_km(order_positions[m[x]], order_positions[m[y]]) 
                                  for x in range(len(m)) for y in range(x+1, len(m)))
    
    seen = {}
    for c in order_candidates:
        k = tuple(c["members"])
        if k not in seen or c["internal_dist"] < seen[k]["internal_dist"]:
            seen[k] = c
            
    order_candidates = list(seen.values())
    
    regression = AGENT_MEMORY.get("last_run_regression", False)
    if regression:
        order_candidates.sort(key=lambda x: (x["internal_dist"], -len(x["members"])))
    else:
        if AGENT_MEMORY.get("total_runs", 0) >= 10 and success_rate > 0.90:
            order_candidates.sort(key=lambda x: (-(len(x["members"])**2), x["internal_dist"]))
        else:
            order_candidates.sort(key=lambda x: (-len(x["members"]), x["internal_dist"]))
            
    order_regions, solo_orders, ord_conflicts = resolve_candidates(order_candidates, n_orders, lenient)
    
    order_to_region_map = {}
    for idx, r in enumerate(order_regions):
        for o in r["members"]:
            order_to_region_map[o] = idx
            
    s2o = {}
    for o, s in o2s_map.items():
        s2o.setdefault(s, []).append(o)
        
    shop_candidates = []
    for i in range(n_shops):
        for j in range(i+1, n_shops):
            if euclidean_km(shop_positions[i], shop_positions[j]) <= 2.0 * radius:
                centers = get_candidate_centers(shop_positions[i], shop_positions[j])
                best_cand = None
                best_count = 0
                for cx, cy in centers:
                    members = []
                    for k in range(n_shops):
                        if euclidean_km((cx, cy), shop_positions[k]) <= radius:
                            members.append(k)
                    count = len(members)
                    if count >= 2:
                        if count > best_count:
                            best_count = count
                            best_cand = {"cx": cx, "cy": cy, "members": sorted(members)}
                if best_cand:
                    shop_candidates.append(best_cand)
                    
    for c in shop_candidates:
        m = c["members"]
        c["internal_dist"] = sum(euclidean_km(shop_positions[m[x]], shop_positions[m[y]]) 
                                  for x in range(len(m)) for y in range(x+1, len(m)))
                                 
    seen_s = {}
    for c in shop_candidates:
        k = tuple(c["members"])
        if k not in seen_s or c["internal_dist"] < seen_s[k]["internal_dist"]:
            seen_s[k] = c
            
    valid_shop_cands = []
    for c in seen_s.values():
        regs = set()
        for s in c["members"]:
            for o in s2o.get(s, []):
                if o in order_to_region_map:
                    regs.add(order_to_region_map[o])
        if len(regs) <= 1:
            valid_shop_cands.append(c)

    if regression:
        valid_shop_cands.sort(key=lambda x: (x["internal_dist"], -len(x["members"])))
    else:
        if AGENT_MEMORY.get("total_runs", 0) >= 10 and success_rate > 0.90:
            valid_shop_cands.sort(key=lambda x: (-(len(x["members"])**2), x["internal_dist"]))
        else:
            valid_shop_cands.sort(key=lambda x: (-len(x["members"]), x["internal_dist"]))
            
    shop_regions, solo_shops, shp_conflicts = resolve_candidates(valid_shop_cands, n_shops, lenient)
    
    edges = build_edges(order_regions, solo_orders, shop_regions, solo_shops, s2o, order_to_region_map, shop_positions)
    
    return edges, order_regions, solo_orders, shop_regions, solo_shops, ord_conflicts + shp_conflicts

def compute_absolute_riders(orders_xy, shops_xy, o2s_map=None, radius=1.0):
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        
        # 1. Build order regions
        order_regions = []
        assigned_orders = set()
        for i in range(n_orders):
            if i in assigned_orders: continue
            region = [i]
            for j in range(i+1, n_orders):
                if j not in assigned_orders and euclidean_km(orders_xy[i], orders_xy[j]) <= radius:
                    region.append(j)
            if len(region) >= 2:
                order_regions.append({"members": region})
                assigned_orders.update(region)
        solo_orders = [i for i in range(n_orders) if i not in assigned_orders]
        
        # 2. Build shop regions
        shop_regions = []
        assigned_shops = set()
        for i in range(n_shops):
            if i in assigned_shops: continue
            region = [i]
            for j in range(i+1, n_shops):
                if j not in assigned_shops and euclidean_km(shops_xy[i], shops_xy[j]) <= radius:
                    region.append(j)
            if len(region) >= 2:
                shop_regions.append({"members": region})
                assigned_shops.update(region)
        solo_shops = [i for i in range(n_shops) if i not in assigned_shops]
        
        # 3. Count riders
        abs_riders = 0
        o_reg_map = {}
        for idx, r in enumerate(order_regions):
            for o in r["members"]: o_reg_map[o] = idx
            
        s_reg_map = {}
        for idx, r in enumerate(shop_regions):
            for s in r["members"]: s_reg_map[s] = idx
            
        sr_to_or = set()
        
        if o2s_map is not None:
            for o, s in o2s_map.items():
                if s in s_reg_map:
                    if o in o_reg_map:
                        sr_to_or.add((s_reg_map[s], o_reg_map[o]))
                    else:
                        abs_riders += 1
                else:
                    abs_riders += 1

            abs_riders += len(sr_to_or)
        else:
            abs_riders = len(order_regions) + len(solo_orders)
            
        return max(1, abs_riders), order_regions, shop_regions, solo_orders, solo_shops
    except Exception as e:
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

def run_delivery_drill(order_positions, shop_positions, rider_positions, radius, o2s_map, drill_num):
    try:
        edges, order_regions, solo_orders, shop_regions, solo_shops, conflicts = build_all_regions(
            order_positions, shop_positions, radius, o2s_map)
            
        for reg in order_regions:
            add_reward(0.5)
            if len(reg["members"]) > 2:
                add_reward(0.1 * (len(reg["members"]) - 2))
        for reg in shop_regions:
            add_reward(0.5)
            if len(reg["members"]) > 2:
                add_reward(0.1 * (len(reg["members"]) - 2))
                
        add_reward(-0.3 * conflicts)
        add_reward(-0.1 * len(solo_orders))
        add_reward(-0.1 * len(solo_shops))
        
        edges.sort(key=lambda e: -len(e["orders"]))
        
        available_riders = list(range(len(rider_positions)))
        rider_assignments = {}
        
        for edge in edges:
            if not available_riders:
                break
            dists = [(euclidean_km((edge["cx"], edge["cy"]), rider_positions[r]), r)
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
                
        undelivered = [i for i in range(len(order_positions)) if i not in delivered]
        add_reward(-0.5 * len(undelivered))
        
        idle_riders = available_riders
        add_reward(-0.2 * len(idle_riders))
        
        if drill_num == 1 and not undelivered:
            add_reward(0.5)
        if not idle_riders:
            add_reward(0.1)
            
        succ_reg = sum(1 for r in order_regions if set(r["members"]).issubset(set(delivered)))
        
        # Check defaults to prevent KeyError if missing
        if "successful_region_deliveries" not in AGENT_MEMORY:
            AGENT_MEMORY["successful_region_deliveries"] = 0
        if "total_regions_formed" not in AGENT_MEMORY:
            AGENT_MEMORY["total_regions_formed"] = 0
            
        AGENT_MEMORY["successful_region_deliveries"] += succ_reg
        AGENT_MEMORY["total_regions_formed"] += len(order_regions)
        if AGENT_MEMORY["total_regions_formed"] > 0:
            AGENT_MEMORY["region_success_rate"] = AGENT_MEMORY["successful_region_deliveries"] / AGENT_MEMORY["total_regions_formed"]
        
        return delivered, undelivered, rider_assignments, idle_riders, order_regions, shop_regions, REWARD_LOG["accumulated"]
    except Exception as e:
        return [], list(range(len(order_positions))), {}, list(range(len(rider_positions))), [], [], REWARD_LOG["accumulated"]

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
        
        # Adaptive difficulty thresholds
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
        
        # Track improvement vs regression
        if len(AGENT_MEMORY["last_10_scores"]) >= 2:
            prev_avg = sum(AGENT_MEMORY["last_10_scores"][:-1]) / (len(AGENT_MEMORY["last_10_scores"]) - 1)
            if score > prev_avg:
                AGENT_MEMORY["improvement_count"] += 1
            else:
                AGENT_MEMORY["regression_count"] += 1
        
        # Save to file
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