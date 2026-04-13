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

def build_regions(points_xy, radius_km):
    try:
        n = len(points_xy)
        adj = {i: [] for i in range(n)}
        
        for i in range(n):
            for j in range(i + 1, n):
                if euclidean_km(points_xy[i], points_xy[j]) <= radius_km + 1e-9:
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
        
        final_regions = []
        assigned = set()
        for c in candidates:
            assigned.update(c)
            cx = sum(points_xy[i][0] for i in c) / len(c)
            cy = sum(points_xy[i][1] for i in c) / len(c)
            final_regions.append({
                "cx": cx,
                "cy": cy,
                "radius": radius_km,
                "members": c
            })
            
        standalone = [i for i in range(n) if i not in assigned]
        return final_regions, standalone
    except Exception:
        return [], list(range(len(points_xy)))

def build_order_regions(orders_xy, radius):
    return build_regions(orders_xy, radius)

def build_shop_regions(shops_xy, radius):
    return build_regions(shops_xy, radius)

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
        
        or_regions, solo_orders = build_order_regions(orders_xy, 1.0)
        sr_regions, solo_shops = build_shop_regions(shops_xy, 1.0)
        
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
        
        or_regions, solo_orders = build_order_regions(orders_xy, radius)
        sr_regions, solo_shops = build_shop_regions(shops_xy, radius)
        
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