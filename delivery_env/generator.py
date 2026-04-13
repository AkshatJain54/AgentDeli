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
            return 0.0001
        R = 6371
        dlat = math.radians(p2[0] - p1[0])
        dlon = math.radians(p2[1] - p1[1])
        a = math.sin(dlat / 2)**2 + math.cos(math.radians(p1[0])) * math.cos(math.radians(p2[0])) * math.sin(dlon / 2)**2
        a = max(0.0, min(1.0, a))
        dist = R * 2 * math.asin(math.sqrt(a))
        return dist if dist > 0 else 0.0001
    except Exception:
        return 0.0001

def get_centroid(points_xy, members):
    if not members:
        return (0, 0)
    cx = sum(points_xy[m][0] for m in members) / len(members)
    cy = sum(points_xy[m][1] for m in members) / len(members)
    return (cx, cy)

def build_circular_regions(points_xy, radius, min_members=2):
    try:
        candidates = {}
        n = len(points_xy)
        for i in range(n):
            for j in range(i + 1, n):
                dist = euclidean_km(points_xy[i], points_xy[j])
                if dist > 2 * radius:
                    continue
                xi, yi = points_xy[i]
                xj, yj = points_xy[j]
                centers = [
                    (xi, yi),
                    (xj, yj),
                    ((xi + xj) / 2, (yi + yj) / 2),
                    (xi + 0.25 * (xj - xi), yi + 0.25 * (yj - yi)),
                    (xi + 0.75 * (xj - xi), yi + 0.75 * (yj - yi)),
                ]
                for cx, cy in centers:
                    members = frozenset(
                        k for k in range(n)
                        if euclidean_km(points_xy[k], (cx, cy)) <= radius
                    )
                    if len(members) >= min_members:
                        if members not in candidates:
                            candidates[members] = {"cx": cx, "cy": cy, "members": members}
        
        result = []
        for members, info in candidates.items():
            result.append({
                "cx": info["cx"],
                "cy": info["cy"],
                "radius": radius,
                "members": sorted(list(members))
            })
        return result
    except Exception:
        return []

def get_shop_to_orders_from_o2s(o2s_map, n_shops):
    s2o = {s: [] for s in range(n_shops)}
    if not o2s_map:
        return s2o
    for o, s in o2s_map.items():
        if s in s2o:
            s2o[s].append(o)
        else:
            s2o[s] = [o]
    return s2o

def build_order_regions(orders_xy, radius, shop_to_orders, shops_xy):
    try:
        if not orders_xy:
            return [], []
            
        candidates = build_circular_regions(orders_xy, radius, min_members=2)
        
        def get_pairwise_dist(members):
            s = 0.0
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    s += euclidean_km(orders_xy[members[i]], orders_xy[members[j]])
            return s
            
        order_to_shop = {}
        for s, orders in shop_to_orders.items():
            for o in orders:
                order_to_shop[o] = s
                
        def can_form_valid_shop_region(o_members):
            try:
                shops = list(set(order_to_shop.get(o, -1) for o in o_members))
                shops = [s for s in shops if 0 <= s < len(shops_xy)]
                if len(shops) < 2:
                    return 0
                for i in range(len(shops)):
                    for j in range(i, len(shops)):
                        xi, yi = shops_xy[shops[i]]
                        xj, yj = shops_xy[shops[j]]
                        centers = [
                            (xi, yi),
                            (xj, yj),
                            ((xi + xj) / 2, (yi + yj) / 2),
                            (xi + 0.25 * (xj - xi), yi + 0.25 * (yj - yi)),
                            (xi + 0.75 * (xj - xi), yi + 0.75 * (yj - yi)),
                        ]
                        for cx, cy in centers:
                            if all(euclidean_km(shops_xy[s], (cx, cy)) <= radius for s in shops):
                                return 1
                return 0
            except Exception:
                return 0

        for c in candidates:
            c["shop_align"] = can_form_valid_shop_region(c["members"])
            c["dist_sum"] = get_pairwise_dist(c["members"])
            
        sorted_candidates = sorted(candidates, key=lambda c: (-len(c["members"]), -c["shop_align"], c["dist_sum"]))
        
        assigned_orders = set()
        final_order_regions = []
        
        for cand in sorted_candidates:
            c_members = set(cand["members"])
            overlap = c_members.intersection(assigned_orders)
            if len(overlap) == 0:
                final_order_regions.append(cand)
                assigned_orders.update(c_members)
            elif 0 < len(overlap) < len(c_members):
                remaining = c_members - assigned_orders
                if len(remaining) >= 2:
                    sub_center = get_centroid(orders_xy, list(remaining))
                    if all(euclidean_km(orders_xy[o], sub_center) <= radius for o in remaining):
                        final_order_regions.append({
                            "cx": sub_center[0],
                            "cy": sub_center[1],
                            "radius": radius,
                            "members": sorted(list(remaining))
                        })
                        assigned_orders.update(remaining)
                        
        solo_orders = [o for o in range(len(orders_xy)) if o not in assigned_orders]
        return final_order_regions, solo_orders
    except Exception:
        return [], list(range(len(orders_xy)))

def build_shop_regions(shops_xy, radius, shop_to_orders, order_regions):
    try:
        if not shops_xy:
            return [], []
            
        o2or = {}
        for i, reg in enumerate(order_regions):
            for o in reg["members"]:
                o2or[o] = i
                
        candidates = build_circular_regions(shops_xy, radius, min_members=2)
        valid_candidates = []
        
        for cand in candidates:
            members = cand["members"]
            all_orders_served = set()
            for s in members:
                all_orders_served.update(shop_to_orders.get(s, []))
                
            regions_touched = set()
            for o in all_orders_served:
                if o in o2or:
                    regions_touched.add(o2or[o])
                    
            if len(regions_touched) <= 1:
                valid_candidates.append(cand)
                
        def count_riders(shop_members):
            all_orders = set()
            for s in shop_members:
                all_orders.update(shop_to_orders.get(s, []))
            rc = len(set(o2or[o] for o in all_orders if o in o2or))
            sc = len(set(o for o in all_orders if o not in o2or))
            return rc + sc
            
        def get_pairwise_dist(members):
            s = 0.0
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    s += euclidean_km(shops_xy[members[i]], shops_xy[members[j]])
            return s
            
        for c in valid_candidates:
            c["riders_needed"] = count_riders(c["members"])
            c["dist_sum"] = get_pairwise_dist(c["members"])
            
        sorted_candidates = sorted(valid_candidates, key=lambda c: (-len(c["members"]), c["riders_needed"], c["dist_sum"]))
        
        assigned_shops = set()
        final_shop_regions = []
        
        for cand in sorted_candidates:
            c_members = set(cand["members"])
            overlap = c_members.intersection(assigned_shops)
            if len(overlap) == 0:
                final_shop_regions.append(cand)
                assigned_shops.update(c_members)
            elif 0 < len(overlap) < len(c_members):
                remaining = c_members - assigned_shops
                if len(remaining) >= 2:
                    sub_center = get_centroid(shops_xy, list(remaining))
                    if all(euclidean_km(shops_xy[s], sub_center) <= radius for s in remaining):
                        final_shop_regions.append({
                            "cx": sub_center[0],
                            "cy": sub_center[1],
                            "radius": radius,
                            "members": sorted(list(remaining))
                        })
                        assigned_shops.update(remaining)
                        
        solo_shops = [s for s in range(len(shops_xy)) if s not in assigned_shops]
        return final_shop_regions, solo_shops
    except Exception:
        return [], list(range(len(shops_xy)))

def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    global LAST_BREAKDOWN_STRING
    try:
        o2s_map = SHARED_O2S_MAP or {}
        n_shops = len(shops_xy)
        shop_to_orders = get_shop_to_orders_from_o2s(o2s_map, n_shops)
        
        or_regions, solo_orders = build_order_regions(orders_xy, 1.0, shop_to_orders, shops_xy)
        sr_regions, solo_shops = build_shop_regions(shops_xy, 1.0, shop_to_orders, or_regions)
        
        o2or = {}
        for i, reg in enumerate(or_regions):
            for o in reg["members"]:
                o2or[o] = i
                
        connection_count = 0
        connection_descriptions = []
        
        for sr in sr_regions:
            all_orders_served = set()
            for s in sr["members"]:
                all_orders_served.update(shop_to_orders.get(s, []))
                
            region_hits = set()
            solos = []
            for o in all_orders_served:
                if o in o2or:
                    region_hits.add(o2or[o])
                elif o in solo_orders:
                    solos.append(o)
                    
            for r in region_hits:
                connection_count += 1
                connection_descriptions.append(f"SR({sr['members']})->OR({or_regions[r]['members']})")
                
            for o in solos:
                connection_count += 1
                connection_descriptions.append(f"SR({sr['members']})->Order{o}")
                
        for ss in solo_shops:
            orders_served = shop_to_orders.get(ss, [])
            region_hits = set()
            solos = []
            for o in orders_served:
                if o in o2or:
                    region_hits.add(o2or[o])
                elif o in solo_orders:
                    solos.append(o)
                    
            for r in region_hits:
                connection_count += 1
                connection_descriptions.append(f"Shop{ss}->OR({or_regions[r]['members']})")
                
            for o in solos:
                connection_count += 1
                connection_descriptions.append(f"Shop{ss}->Order{o}")
                
        LAST_BREAKDOWN_STRING = " | ".join(connection_descriptions) if connection_descriptions else "No connections"
        return (max(1, connection_count), or_regions, sr_regions, solo_orders, solo_shops)
    except Exception as e:
        LAST_BREAKDOWN_STRING = f"Error: {e}"
        return (1, [], [], [], [])

def decide_difficulty(n_riders, abs_riders):
    try:
        ratio = n_riders / max(abs_riders, 1)
        easy_t = AGENT_MEMORY.get("difficulty_history", {}).get("easy", {}).get("threshold_pct", 1.0)
        med_lo, med_hi = AGENT_MEMORY.get("difficulty_history", {}).get("medium", {}).get("threshold_range", [0.45, 0.99])
        hard_lo, hard_hi = AGENT_MEMORY.get("difficulty_history", {}).get("hard", {}).get("threshold_range", [0.20, 0.45])
        
        if ratio >= easy_t:
            return ("easy", 1.0)
        elif ratio >= med_lo:
            return ("medium", 1.5)
        elif ratio >= hard_lo:
            return ("hard", 2.0)
        else:
            return ("super_hard", 2.5)
    except Exception:
        return ("easy", 1.0)

def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        o2s_map = context.get("o2s_map", {})
        n_shops = len(shops_xy)
        shop_to_orders = get_shop_to_orders_from_o2s(o2s_map, n_shops)
        
        or_regions, solo_orders = build_order_regions(orders_xy, radius, shop_to_orders, shops_xy)
        sr_regions, solo_shops = build_shop_regions(shops_xy, radius, shop_to_orders, or_regions)
        
        shop_units = []
        for sr in sr_regions:
            centroid = get_centroid(shops_xy, sr["members"])
            orders_served = set()
            for s in sr["members"]:
                orders_served.update(shop_to_orders.get(s, []))
            shop_units.append({
                "pos": centroid,
                "shops": sr["members"],
                "orders": list(orders_served),
                "is_region": True
            })
            
        for s in solo_shops:
            shop_units.append({
                "pos": shops_xy[s],
                "shops": [s],
                "orders": shop_to_orders.get(s, []),
                "is_region": False
            })
            
        unassigned_units = list(shop_units)
        unassigned_riders = list(range(len(riders_xy)))
        rider_asgn = {}
        
        while unassigned_units and unassigned_riders:
            preferences = {}
            for u_idx, unit in enumerate(unassigned_units):
                dists = sorted(unassigned_riders, key=lambda r: euclidean_km(unit["pos"], riders_xy[r]))
                preferences[u_idx] = dists
                
            claimed = defaultdict(list)
            for u_idx in range(len(unassigned_units)):
                if preferences[u_idx]:
                    claimed[preferences[u_idx][0]].append(u_idx)
                    
            assigned_this_round = set()
            
            for rider, wanting_units in claimed.items():
                if len(wanting_units) == 1:
                    u_idx = wanting_units[0]
                    unit = unassigned_units[u_idx]
                    rider_asgn[rider] = {
                        "shops": unit["shops"],
                        "orders": list(unit["orders"])
                    }
                    assigned_this_round.add(u_idx)
                    unassigned_riders.remove(rider)
                else:
                    def worst_2nd_dist(u_idx):
                        prefs = preferences[u_idx]
                        if len(prefs) >= 2:
                            return euclidean_km(unassigned_units[u_idx]["pos"], riders_xy[prefs[1]])
                        return float('inf')
                    
                    winner_idx = max(wanting_units, key=worst_2nd_dist)
                    unit = unassigned_units[winner_idx]
                    rider_asgn[rider] = {
                        "shops": unit["shops"],
                        "orders": list(unit["orders"])
                    }
                    assigned_this_round.add(winner_idx)
                    unassigned_riders.remove(rider)
                    
            for u_idx in sorted(assigned_this_round, reverse=True):
                unassigned_units.pop(u_idx)
                
        delivered = []
        for rider, info in rider_asgn.items():
            delivered.extend(info["orders"])
        delivered = list(set(delivered))
        undelivered = [o for o in range(len(orders_xy)) if o not in delivered]
        
        idle_riders = [r for r in range(len(riders_xy)) if r not in rider_asgn]
        
        for r in or_regions:
            add_reward(0.5)
            if len(r["members"]) > 2:
                add_reward(0.1 * (len(r["members"]) - 2))
        for r in sr_regions:
            add_reward(0.5)
            if len(r["members"]) > 2:
                add_reward(0.1 * (len(r["members"]) - 2))
                
        add_reward(-0.1 * len(solo_orders))
        add_reward(-0.1 * len(solo_shops))
        add_reward(1.0 * len(delivered))
        add_reward(-0.5 * len(undelivered))
        for rider, info in rider_asgn.items():
            if len(info.get("orders", [])) >= 3:
                add_reward(0.2)
        add_reward(-0.2 * len(idle_riders))
        
        drill_num = context.get("drill_num", 1)
        if drill_num == 1 and not undelivered:
            add_reward(0.5)
        if drill_num > 1:
            add_reward(-0.1)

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
        
        dh = AGENT_MEMORY["difficulty_history"][difficulty]
        dh["runs"].append(score)
        if len(dh["runs"]) > 20:
            dh["runs"].pop(0)
        dh["avg_score"] = sum(dh["runs"]) / max(1, len(dh["runs"]))
        
        if len(dh["runs"]) >= 5:
            avg = dh["avg_score"]
            if difficulty == "easy":
                if avg > 0.88: dh["threshold_pct"] = min(1.5, dh["threshold_pct"] + 0.05)
                elif avg < 0.60: dh["threshold_pct"] = max(0.8, dh["threshold_pct"] - 0.05)
            elif difficulty == "medium":
                lo, hi = dh["threshold_range"]
                if avg > 0.85: dh["threshold_range"] = [min(lo + 0.03, 0.70), hi]
                elif avg < 0.50: dh["threshold_range"] = [max(lo - 0.03, 0.10), hi]
            elif difficulty == "hard":
                lo, hi = dh["threshold_range"]
                if avg > 0.85: dh["threshold_range"] = [min(lo + 0.03, 0.40), hi]
                elif avg < 0.50: dh["threshold_range"] = [max(lo - 0.03, 0.10), hi]
        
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
            pass
    except Exception:
        pass