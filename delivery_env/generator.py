import math
import random
import json
import os
from collections import defaultdict

AGENT_MEMORY = {
    "total_runs": 0,
    "difficulty_history": {
        "easy":       {"runs":[], "avg_score":0.0, "threshold_pct":1.0},
        "medium":     {"runs":[], "avg_score":0.0, "threshold_range":[0.45, 0.99]},
        "hard":       {"runs":[], "avg_score":0.0, "threshold_range":[0.20, 0.45]},
        "super_hard": {"runs":[], "avg_score":0.0, "threshold_pct":0.20}
    },
    "region_success_rate": 0.0,
    "last_10_scores": [],
    "strategy": "normal",
    "improvement_count": 0,
    "regression_count": 0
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

def reset_rewards():
    REWARD_LOG["accumulated"] = 0.0
    REWARD_LOG["events"] = []

def add_reward(val):
    REWARD_LOG["accumulated"] += val

def euclidean_km(p1, p2):
    try:
        if p1 == p2:
            return 0.0
        R = 6371
        dlat = math.radians(p2[0] - p1[0])
        dlon = math.radians(p2[1] - p1[1])
        a = math.sin(dlat / 2)**2 + math.cos(math.radians(p1[0])) * math.cos(math.radians(p2[0])) * math.sin(dlon / 2)**2
        a = max(0.0, min(1.0, a))
        return R * 2 * math.asin(math.sqrt(a))
    except Exception:
        return 0.0

def build_candidate_circles(points_xy, radius_km):
    try:
        candidates = []
        n = len(points_xy)
        
        if n > 100:
            assigned = set()
            for i in range(n):
                if i in assigned: continue
                members = [j for j in range(n) if euclidean_km(points_xy[i], points_xy[j]) <= radius_km + 1e-9]
                if len(members) >= 2:
                    candidates.append({"center": points_xy[i], "members": members})
                    assigned.update(members)
            return candidates
            
        for i in range(n):
            for j in range(i+1, n):
                if euclidean_km(points_xy[i], points_xy[j]) <= 2 * radius_km + 1e-9:
                    cx = (points_xy[i][0] + points_xy[j][0]) / 2.0
                    cy = (points_xy[i][1] + points_xy[j][1]) / 2.0
                    members = [k for k in range(n) if euclidean_km((cx, cy), points_xy[k]) <= radius_km + 1e-9]
                    if len(members) >= 2:
                        candidates.append({"center": (cx, cy), "members": members})
                        
        for i in range(n):
            cx, cy = points_xy[i]
            members = [k for k in range(n) if euclidean_km((cx, cy), points_xy[k]) <= radius_km + 1e-9]
            if len(members) >= 2:
                candidates.append({"center": (cx, cy), "members": members})
                
        return candidates
    except Exception:
        return []

def select_regions(candidates, points_xy, radius_km):
    try:
        def compactness(members):
            s = 0.0
            for i in range(len(members)):
                for j in range(i+1, len(members)):
                    s += euclidean_km(points_xy[members[i]], points_xy[members[j]])
            return s
            
        candidates_sorted = sorted(candidates, key=lambda c: (-len(c["members"]), compactness(c["members"])))
        
        selected_regions = []
        covered_points = set()
        
        for cand in candidates_sorted:
            c_members = set(cand["members"])
            if len(c_members) >= 2 and len(c_members.intersection(covered_points)) == 0:
                selected_regions.append(cand)
                covered_points.update(c_members)
                
        n = len(points_xy)
        standalone = [i for i in range(n) if i not in covered_points]
        
        final_regions = []
        for r in selected_regions:
            members = sorted(list(r["members"]))
            cx = sum(points_xy[m][0] for m in members) / len(members)
            cy = sum(points_xy[m][1] for m in members) / len(members)
            final_regions.append({
                "cx": cx,
                "cy": cy,
                "radius": radius_km,
                "members": members
            })
            
        return final_regions, standalone
    except Exception:
        return [], list(range(len(points_xy)))

def cross_validate_regions(order_regions, shop_regions, standalone_orders, standalone_shops, shop_to_orders, orders_xy, shops_xy, radius_km):
    try:
        o2or = {}
        for i, reg in enumerate(order_regions):
            for o in reg["members"]:
                o2or[o] = i
                
        for sr in shop_regions:
            or_destinations = set()
            for s in sr["members"]:
                for o in shop_to_orders.get(s, []):
                    if o in o2or:
                        or_destinations.add(o2or[o])
                        
            or_list = list(or_destinations)
            merged_something = True
            while merged_something and len(or_list) >= 2:
                merged_something = False
                for i in range(len(or_list)):
                    for j in range(i+1, len(or_list)):
                        r1 = or_list[i]
                        r2 = or_list[j]
                        if r1 == -1 or r2 == -1: continue
                        
                        m1 = order_regions[r1]["members"]
                        m2 = order_regions[r2]["members"]
                        combined_members = m1 + m2
                        
                        def can_fit_in_circle(members):
                            for mi in members:
                                for mj in members:
                                    cx = (orders_xy[mi][0] + orders_xy[mj][0]) / 2.0
                                    cy = (orders_xy[mi][1] + orders_xy[mj][1]) / 2.0
                                    if all(euclidean_km((cx, cy), orders_xy[mk]) <= radius_km + 1e-9 for mk in members):
                                        return True
                            return False
                            
                        if can_fit_in_circle(combined_members):
                            order_regions[r1]["members"] = sorted(combined_members)
                            order_regions[r1]["cx"] = sum(orders_xy[m][0] for m in combined_members) / len(combined_members)
                            order_regions[r1]["cy"] = sum(orders_xy[m][1] for m in combined_members) / len(combined_members)
                            
                            order_regions[r2]["members"] = []
                            for m in combined_members:
                                o2or[m] = r1
                                
                            or_list[j] = -1
                            merged_something = True
                            break
                    if merged_something:
                        break
                or_list = [x for x in or_list if x != -1]
                
        new_order_regions = []
        new_o2or = {}
        for r in order_regions:
            if r["members"]:
                new_idx = len(new_order_regions)
                new_order_regions.append(r)
                for o in r["members"]:
                    new_o2or[o] = new_idx
        order_regions = new_order_regions
        o2or = new_o2or
        
        s2or = {}
        for i, reg in enumerate(shop_regions):
            for s in reg["members"]:
                s2or[s] = i
                
        stands_to_remove = set()
        
        for s in standalone_shops:
            if s in stands_to_remove: continue
            
            ors_supplied = set()
            for o in shop_to_orders.get(s, []):
                if o in o2or:
                    ors_supplied.add(o2or[o])
                    
            if not ors_supplied: continue
            
            for s2 in range(len(shops_xy)):
                if s == s2: continue
                common_or = False
                for o2 in shop_to_orders.get(s2, []):
                    if o2 in o2or and o2or[o2] in ors_supplied:
                        common_or = True
                        break
                        
                if common_or:
                    if euclidean_km(shops_xy[s], shops_xy[s2]) <= 2 * radius_km + 1e-9:
                        if s2 in standalone_shops and s2 not in stands_to_remove:
                            cx = (shops_xy[s][0] + shops_xy[s2][0]) / 2.0
                            cy = (shops_xy[s][1] + shops_xy[s2][1]) / 2.0
                            shop_regions.append({
                                "cx": cx,
                                "cy": cy,
                                "radius": radius_km,
                                "members": sorted([s, s2])
                            })
                            stands_to_remove.add(s)
                            stands_to_remove.add(s2)
                            break
                        elif s2 in s2or:
                            r_idx = s2or[s2]
                            members = shop_regions[r_idx]["members"] + [s]
                            
                            def can_fit_in_circle(mems):
                                for mi in mems:
                                    for mj in mems:
                                        cx = (shops_xy[mi][0] + shops_xy[mj][0]) / 2.0
                                        cy = (shops_xy[mi][1] + shops_xy[mj][1]) / 2.0
                                        if all(euclidean_km((cx, cy), shops_xy[mk]) <= radius_km + 1e-9 for mk in mems):
                                            return True
                                return False
                                
                            if can_fit_in_circle(members):
                                shop_regions[r_idx]["members"] = sorted(members)
                                shop_regions[r_idx]["cx"] = sum(shops_xy[m][0] for m in members) / len(members)
                                shop_regions[r_idx]["cy"] = sum(shops_xy[m][1] for m in members) / len(members)
                                stands_to_remove.add(s)
                                s2or[s] = r_idx
                                break
                                
        standalone_shops = [x for x in standalone_shops if x not in stands_to_remove]
        return order_regions, shop_regions, standalone_orders, standalone_shops
    except Exception:
        return order_regions, shop_regions, standalone_orders, standalone_shops

def enforce_shop_assignment(o2s_map, n_orders, n_shops):
    try:
        s2o = {s: [] for s in range(n_shops)}
        if o2s_map:
            for o, s in o2s_map.items():
                if 0 <= s < n_shops:
                    s2o[s].append(o)
                    
        empty_shops = [s for s, ords in s2o.items() if not ords]
        
        if not empty_shops and sum(len(ords) for ords in s2o.values()) == n_orders:
            return s2o
            
        s2o_new = {s: [] for s in range(n_shops)}
        orders = list(range(n_orders))
        shops = list(range(n_shops))
        
        random.shuffle(orders)
        random.shuffle(shops)
        
        for i in range(n_shops):
            s2o_new[shops[i]].append(orders[i])
            
        for i in range(n_shops, n_orders):
            s2o_new[random.choice(shops)].append(orders[i])
            
        return s2o_new
    except Exception:
        return {s: [] for s in range(n_shops)}

def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    global LAST_BREAKDOWN_STRING
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        o2s_map = SHARED_O2S_MAP or {}
        shop_to_orders = enforce_shop_assignment(o2s_map, n_orders, n_shops)
        
        oc = build_candidate_circles(orders_xy, 1.0)
        or_regions, solo_orders = select_regions(oc, orders_xy, 1.0)
        
        sc = build_candidate_circles(shops_xy, 1.0)
        sr_regions, solo_shops = select_regions(sc, shops_xy, 1.0)
        
        or_regions, sr_regions, solo_orders, solo_shops = cross_validate_regions(
            or_regions, sr_regions, solo_orders, solo_shops, shop_to_orders, orders_xy, shops_xy, 1.0
        )
        
        o2or = {}
        for i, reg in enumerate(or_regions):
            for o in reg["members"]:
                o2or[o] = i
                
        absolute_riders = 0
        connection_descriptions = []
        
        for sr in sr_regions:
            orders_in_sr = set()
            for s in sr["members"]:
                orders_in_sr.update(shop_to_orders.get(s, []))
                
            dest_regions = set()
            dest_solos = set()
            for o in orders_in_sr:
                if o in o2or:
                    dest_regions.add(o2or[o])
                else:
                    dest_solos.add(o)
                    
            reg_riders = len(dest_regions) + len(dest_solos)
            absolute_riders += reg_riders
            connection_descriptions.append(f"SR({sr['members']})->{reg_riders}d")
            
        for s in solo_shops:
            orders_in_s = shop_to_orders.get(s, [])
            dest_regions = set()
            dest_solos = set()
            for o in orders_in_s:
                if o in o2or:
                    dest_regions.add(o2or[o])
                else:
                    dest_solos.add(o)
                    
            s_riders = len(dest_regions) + len(dest_solos)
            absolute_riders += s_riders
            connection_descriptions.append(f"SoloS({s})->{s_riders}d")
            
        LAST_BREAKDOWN_STRING = " | ".join(connection_descriptions) if connection_descriptions else "No connections"
        return (max(1, absolute_riders), or_regions, sr_regions, solo_orders, solo_shops)
    except Exception as e:
        LAST_BREAKDOWN_STRING = f"Error: {e}"
        return (1, [], [], [], [])

def decide_difficulty(n_riders, absolute_riders):
    try:
        user_r = float(n_riders)
        abs_r = float(max(1, absolute_riders))
        if user_r >= abs_r: 
            return ("easy", 1.0)
        elif abs_r * 0.45 <= user_r < abs_r: 
            return ("medium", 1.5)
        elif abs_r * 0.20 <= user_r < abs_r * 0.45: 
            return ("hard", 2.0)
        else: 
            return ("super_hard", 2.5)
    except Exception:
        return ("easy", 1.0)

def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        o2s_map = context.get("o2s_map", {})
        shop_to_orders = enforce_shop_assignment(o2s_map, n_orders, n_shops)
        
        oc = build_candidate_circles(orders_xy, radius)
        or_regions, solo_orders = select_regions(oc, orders_xy, radius)
        
        sc = build_candidate_circles(shops_xy, radius)
        sr_regions, solo_shops = select_regions(sc, shops_xy, radius)
        
        or_regions, sr_regions, solo_orders, solo_shops = cross_validate_regions(
            or_regions, sr_regions, solo_orders, solo_shops, shop_to_orders, orders_xy, shops_xy, radius
        )
        
        o2or = {}
        for i, reg in enumerate(or_regions):
            for o in reg["members"]:
                o2or[o] = i
                
        delivery_tasks = []
        for sr in sr_regions:
            orders_by_dest = defaultdict(list)
            for s in sr["members"]:
                for o in shop_to_orders.get(s, []):
                    if o in o2or:
                        orders_by_dest[f"or_{o2or[o]}"].append(o)
                    else:
                        orders_by_dest[f"solo_{o}"].append(o)
                        
            for dest_k, ords in orders_by_dest.items():
                delivery_tasks.append({
                    "pos": (sr["cx"], sr["cy"]),
                    "shops": sr["members"],
                    "orders": ords
                })
                
        for s in solo_shops:
            orders_by_dest = defaultdict(list)
            for o in shop_to_orders.get(s, []):
                if o in o2or:
                    orders_by_dest[f"or_{o2or[o]}"].append(o)
                else:
                    orders_by_dest[f"solo_{o}"].append(o)
                    
            for dest_k, ords in orders_by_dest.items():
                delivery_tasks.append({
                    "pos": shops_xy[s],
                    "shops": [s],
                    "orders": ords
                })
                
        unassigned_tasks = list(delivery_tasks)
        unassigned_riders = list(range(len(riders_xy)))
        rider_asgn = {}
        
        while unassigned_tasks and unassigned_riders:
            preferences = {}
            for i, task in enumerate(unassigned_tasks):
                valid_r = []
                for r in unassigned_riders:
                    if euclidean_km(task["pos"], riders_xy[r]) <= radius + 1e-9:
                        valid_r.append(r)
                valid_r.sort(key=lambda r: euclidean_km(task["pos"], riders_xy[r]))
                preferences[i] = valid_r
                
            claimed = defaultdict(list)
            for i in range(len(unassigned_tasks)):
                if preferences[i]:
                    claimed[preferences[i][0]].append(i)
                    
            if not claimed:
                break
                
            assigned_this_round = set()
            
            for rider, claiming_tasks in claimed.items():
                if len(claiming_tasks) == 1:
                    winner = claiming_tasks[0]
                else:
                    def worst_2nd_dist(idx):
                        prefs = preferences[idx]
                        if len(prefs) >= 2:
                            return euclidean_km(unassigned_tasks[idx]["pos"], riders_xy[prefs[1]])
                        return float('inf')
                    winner = max(claiming_tasks, key=worst_2nd_dist)
                    
                task = unassigned_tasks[winner]
                rider_asgn[rider] = {
                    "shops": list(task["shops"]),
                    "orders": list(task["orders"])
                }
                assigned_this_round.add(winner)
                unassigned_riders.remove(rider)
                
            unassigned_tasks = [t for i, t in enumerate(unassigned_tasks) if i not in assigned_this_round]
            
        delivered = []
        for info in rider_asgn.values():
            delivered.extend(info["orders"])
        delivered = list(set(delivered))
        undelivered = [o for o in range(n_orders) if o not in delivered]
        idle_riders = [r for r in range(len(riders_xy)) if r not in rider_asgn]
        
        add_reward(1.0 * len(delivered))
        add_reward(-0.5 * len(undelivered))
        for info in rider_asgn.values():
            if len(info.get("orders", [])) >= 3:
                add_reward(0.2)
        add_reward(-0.2 * len(idle_riders))

        return (delivered, undelivered, rider_asgn, idle_riders, or_regions, sr_regions)
        
    except Exception as e:
        return ([], list(range(len(orders_xy))), {}, list(range(len(riders_xy))), [], [])

def update_agent_memory(difficulty, score):
    try:
        AGENT_MEMORY["total_runs"] += 1
        scores = AGENT_MEMORY["last_10_scores"]
        scores.append(score)
        if len(scores) > 10:
            scores.pop(0)
            
        dh = AGENT_MEMORY["difficulty_history"].get(difficulty)
        if dh:
            dh["runs"].append(score)
            if len(dh["runs"]) > 20:
                dh["runs"].pop(0)
            dh["avg_score"] = sum(dh["runs"]) / max(1, len(dh["runs"]))
        
        if len(scores) >= 2:
            prev_avg = sum(scores[:-1]) / (len(scores) - 1)
            if score > prev_avg:
                AGENT_MEMORY["improvement_count"] += 1
            else:
                AGENT_MEMORY["regression_count"] += 1
                
        try:
            with open("/app/agent_memory.json", "w") as f:
                json.dump(AGENT_MEMORY, f)
        except Exception:
            try:
                _MEMORY_FILE = os.path.join(os.path.dirname(__file__), "..", "agent_memory.json")
                with open(_MEMORY_FILE, "w") as f:
                    json.dump(AGENT_MEMORY, f)
            except Exception:
                pass
    except Exception:
        pass