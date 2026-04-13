REWARD_LOG = []
import math
import random
import os
import json
from collections import Counter

_reward_log = []

AGENT_MEMORY_FILE = "agent_memory.json"

AGENT_MEMORY = {
  "total_runs": 0,
  "difficulty_history": {
    "easy":       {"runs":[], "avg_score":0.0, "threshold_pct":1.0},
    "medium":     {"runs":[], "avg_score":0.0, "threshold_range":[0.45,0.99]},
    "hard":       {"runs":[], "avg_score":0.0, "threshold_range":[0.20,0.45]},
    "super_hard": {"runs":[], "avg_score":0.0, "threshold_pct":0.20}
  },
  "region_success_rate": 0.0,
  "last_10_scores": [],
  "strategy": "normal",
  "radius_tolerance": 1.0,
  "improvement_count": 0,
  "regression_count": 0,
  "last_regression_params": {}
}

def load_agent_memory():
    global AGENT_MEMORY
    try:
        if os.path.exists(AGENT_MEMORY_FILE):
            with open(AGENT_MEMORY_FILE, 'r') as f:
                data = json.load(f)
                for k, v in data.items():
                    if k in AGENT_MEMORY:
                        if isinstance(v, dict) and k == "difficulty_history":
                            for dk, dv in v.items():
                                if dk in AGENT_MEMORY[k]:
                                    AGENT_MEMORY[k][dk].update(dv)
                        else:
                            AGENT_MEMORY[k] = v
    except Exception:
        pass

def save_agent_memory():
    try:
        with open(AGENT_MEMORY_FILE, 'w') as f:
            json.dump(AGENT_MEMORY, f, indent=2)
    except Exception:
        pass

# Initialize memory on module load
load_agent_memory()

def reset_rewards():
    """Reset the reward log for a new episode."""
    global _reward_log
    try:
        _reward_log = []
    except Exception:
        pass

def get_city_km_bounds(city):
    bounds = {
        "mumbai": (-15, 15, -15, 15),
        "delhi": (-20, 20, -20, 20),
        "bengaluru": (-18, 18, -18, 18)
    }
    return bounds.get(city.lower(), (-10, 10, -10, 10))

def generate_random_positions(n, city):
    bounds = get_city_km_bounds(city)
    min_x, max_x, min_y, max_y = bounds
    return [(random.uniform(min_x, max_x), random.uniform(min_y, max_y)) for _ in range(n)]

def euclidean_km(p1, p2):
    try:
        if p1 == p2:
            return 0.0001
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    except Exception:
        return 0.0001

def build_circular_regions(points_xy, radius, min_members=2):
    try:
        candidates = []
        seen = set()
        n = len(points_xy)
        
        for i in range(n):
            for j in range(i + 1, n):
                p1 = points_xy[i]
                p2 = points_xy[j]
                if euclidean_km(p1, p2) <= 2 * radius:
                    # Try 5 center geometries
                    centers = [
                        p1,
                        p2,
                        ((p1[0]+p2[0])/2.0, (p1[1]+p2[1])/2.0),
                        (p1[0]*0.75 + p2[0]*0.25, p1[1]*0.75 + p2[1]*0.25),
                        (p1[0]*0.25 + p2[0]*0.75, p1[1]*0.25 + p2[1]*0.75)
                    ]
                    
                    for c in centers:
                        members = []
                        for k in range(n):
                            if euclidean_km(points_xy[k], c) <= radius:
                                members.append(k)
                        
                        if len(members) >= min_members:
                            m_tuple = tuple(sorted(members))
                            if m_tuple not in seen:
                                seen.add(m_tuple)
                                cx = sum(points_xy[m][0] for m in members) / max(len(members), 1)
                                cy = sum(points_xy[m][1] for m in members) / max(len(members), 1)
                                candidates.append({
                                    "cx": cx, "cy": cy, 
                                    "radius": radius, 
                                    "members": list(members)
                                })
        return candidates
    except Exception:
        return []

def assign_shops_to_orders(n_orders, n_shops):
    try:
        if n_shops == 0:
            return {}
        if n_orders == 0:
            return {i: [] for i in range(n_shops)}
            
        shop_to_orders = {i: [] for i in range(n_shops)}
        
        n_assigned = min(n_orders, n_shops)
        all_orders = list(range(n_orders))
        random.shuffle(all_orders)
        
        for i in range(n_assigned):
            shop_to_orders[i].append(all_orders[i])
            
        for o in all_orders[n_assigned:]:
            s = random.randint(0, n_assigned - 1)
            shop_to_orders[s].append(o)
            
        return shop_to_orders
    except Exception:
        return {0: list(range(n_orders))}

def compute_order_region_efficiency(or_cand, shop_to_orders, order_to_shop, shop_candidates):
    try:
        members = or_cand["members"]
        shops_serving = list(set(
            order_to_shop.get(o, -1) for o in members 
            if order_to_shop.get(o, -1) >= 0))
        
        if not shops_serving:
            return 0
            
        shop_counts = Counter(order_to_shop.get(o, -1) for o in members)
        max_from_one_shop = max(shop_counts.values()) if shop_counts else 0
        
        riders_saved_case1 = max_from_one_shop - 1 if max_from_one_shop > 1 else 0
        
        riders_saved_case2 = 0
        for sc in shop_candidates:
            sc_members = set(sc["members"])
            if set(shops_serving) <= sc_members:
                riders_saved_case2 = len(shops_serving) - 1
                break
                
        return max(riders_saved_case1, riders_saved_case2)
    except Exception:
        return 0

def saves_riders(shop_members, orders_served, order_to_or_idx):
    try:
        if len(shop_members) < 2:
            return False
        or_indices = set(order_to_or_idx.get(o, -1) for o in orders_served)
        if len(or_indices) == 1:
            return len(shop_members) > 1
        return False
    except Exception:
        return False

def make_sub_region(point_indices, radius, points_xy):
    try:
        if len(point_indices) < 2:
            return None
        pts = [points_xy[i] for i in point_indices]
        cx = sum(p[0] for p in pts) / max(len(pts), 1)
        cy = sum(p[1] for p in pts) / max(len(pts), 1)
        if all(euclidean_km(p, (cx, cy)) <= radius * 1.1 for p in pts):
            return {
                "cx": cx, "cy": cy,
                "radius": radius,
                "members": sorted(point_indices)
            }
        return None
    except Exception:
        return None

def resolve_region_conflicts(order_candidates, shop_candidates, order_to_shop, shop_to_orders, n_orders, n_shops, points_xy):
    try:
        order_candidates_sorted = sorted(
            order_candidates,
            key=lambda c: (len(c["members"]), compute_order_region_efficiency(c, shop_to_orders, order_to_shop, shop_candidates)),
            reverse=True
        )
        
        assigned_orders = set()
        final_or = []
        
        for cand in order_candidates_sorted:
            members = set(cand["members"])
            conflict = members & assigned_orders
            
            if not conflict:
                efficiency = compute_order_region_efficiency(cand, shop_to_orders, order_to_shop, shop_candidates)
                if efficiency > 0:
                    final_or.append(cand)
                    assigned_orders |= members
            else:
                remaining = members - assigned_orders
                if len(remaining) >= 2:
                    sub_cand = make_sub_region(list(remaining), cand["radius"], points_xy)
                    if sub_cand:
                        efficiency = compute_order_region_efficiency(sub_cand, shop_to_orders, order_to_shop, shop_candidates)
                        if efficiency > 0:
                            final_or.append(sub_cand)
                            assigned_orders |= remaining
                            
        solo_orders = [i for i in range(n_orders) if i not in assigned_orders]
        
        order_to_or_idx = {}
        for idx, region in enumerate(final_or):
            for o in region["members"]:
                order_to_or_idx[o] = idx
        for o in solo_orders:
            order_to_or_idx[o] = -1
            
        valid_sr_candidates = []
        for sc in shop_candidates:
            shops = sc["members"]
            orders_served = []
            for s in shops:
                orders_served.extend(shop_to_orders.get(s, []))
                
            if not orders_served:
                valid_sr_candidates.append(sc)
                continue
                
            or_indices = set(order_to_or_idx.get(o, -1) for o in orders_served)
            if len(or_indices) == 1:
                valid_sr_candidates.append(sc)
                
        valid_sr_candidates.sort(key=lambda c: len(c["members"]), reverse=True)
        
        assigned_shops = set()
        final_sr = []
        
        for sc in valid_sr_candidates:
            members = set(sc["members"])
            if not (members & assigned_shops):
                orders_served = []
                for s in members:
                    orders_served.extend(shop_to_orders.get(s, []))
                if saves_riders(members, orders_served, order_to_or_idx):
                    final_sr.append(sc)
                    assigned_shops |= members
                    
        solo_shops = [i for i in range(n_shops) if i not in assigned_shops]
        
        return final_or, final_sr, solo_orders, solo_shops
    except Exception:
        return [], [], list(range(n_orders)), list(range(n_shops))

def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        
        seed = int(sum(sum(p) for p in orders_xy) * 1000) if orders_xy else 42
        old_state = random.getstate()
        random.seed(seed)
        shop_to_orders = assign_shops_to_orders(n_orders, n_shops)
        random.setstate(old_state)
        
        order_to_shop = {}
        for s, orders in shop_to_orders.items():
            for o in orders:
                order_to_shop[o] = s
                
        order_candidates = build_circular_regions(orders_xy, radius)
        shop_candidates = build_circular_regions(shops_xy, radius)
        
        final_or, final_sr, solo_orders, solo_shops = resolve_region_conflicts(
            order_candidates, shop_candidates, order_to_shop, shop_to_orders, n_orders, n_shops, orders_xy
        )
        
        abs_riders = 0
        order_locations = {}
        for idx, reg in enumerate(final_or):
            for o in reg["members"]:
                order_locations[o] = f"or_{idx}"
        for o in solo_orders:
            order_locations[o] = f"solo_{o}"
            
        for idx, reg in enumerate(final_sr):
            destinations = set()
            for s in reg["members"]:
                for o in shop_to_orders.get(s, []):
                    destinations.add(order_locations.get(o))
            abs_riders += len(destinations)
            
        for s in solo_shops:
            destinations = set()
            for o in shop_to_orders.get(s, []):
                destinations.add(order_locations.get(o))
            abs_riders += len(destinations)
            
        return max(1, abs_riders), final_or, final_sr, solo_orders, solo_shops
    except Exception:
        return 1, [], [], list(range(len(orders_xy))), list(range(len(shops_xy)))

def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        n_riders = len(riders_xy)
        
        shop_to_orders = context.get("shop_to_orders")
        if not shop_to_orders:
            shop_to_orders = assign_shops_to_orders(n_orders, n_shops)
            context["shop_to_orders"] = shop_to_orders
            
        order_to_shop = {}
        for s, orders in shop_to_orders.items():
            for o in orders:
                order_to_shop[o] = s
                
        strat = context.get("strategy", AGENT_MEMORY.get("strategy", "normal"))
        adj_radius = radius
        if strat == "conservative":
            adj_radius *= 0.9
        elif strat == "aggressive":
            adj_radius *= 1.1
            
        order_candidates = build_circular_regions(orders_xy, adj_radius)
        shop_candidates = build_circular_regions(shops_xy, adj_radius)
        
        final_or, final_sr, solo_orders, solo_shops = resolve_region_conflicts(
            order_candidates, shop_candidates, order_to_shop, shop_to_orders, n_orders, n_shops, orders_xy
        )
        
        order_locations = {}
        for idx, reg in enumerate(final_or):
            for o in reg["members"]:
                order_locations[o] = f"or_{idx}"
        for o in solo_orders:
            order_locations[o] = f"solo_{o}"
            
        tasks = []
        for idx, reg in enumerate(final_sr):
            dest_map = {}
            for s in reg["members"]:
                for o in shop_to_orders.get(s, []):
                    dest = order_locations.get(o)
                    if dest not in dest_map:
                        dest_map[dest] = []
                    dest_map[dest].append(o)
            for dest, ords in dest_map.items():
                tasks.append({'orders': ords, 'handled': False})
                
        for s in solo_shops:
            dest_map = {}
            for o in shop_to_orders.get(s, []):
                dest = order_locations.get(o)
                if dest not in dest_map:
                    dest_map[dest] = []
                dest_map[dest].append(o)
            for dest, ords in dest_map.items():
                tasks.append({'orders': ords, 'handled': False})
                
        unassigned_riders = list(range(n_riders))
        rider_asgn = {}
        delivered = []
        undelivered = list(range(n_orders))
        
        for task in tasks:
            if not unassigned_riders:
                break
            r = unassigned_riders.pop(0)
            rider_asgn[r] = task['orders']
            delivered.extend(task['orders'])
            for o in task['orders']:
                if o in undelivered:
                    undelivered.remove(o)
            task['handled'] = True
            
        idle_riders = unassigned_riders
        
        drills_so_far = context.get("drill_index", 1)
        raw_reward = 0.0
        
        for reg in final_or:
            raw_reward += 0.5 + 0.1 * max(0, len(reg["members"]) - 2)
        for reg in final_sr:
            raw_reward += 0.5 + 0.1 * max(0, len(reg["members"]) - 2)
            
        raw_reward -= 0.1 * len(solo_orders)
        raw_reward -= 0.1 * len(solo_shops)
        
        rejected_conflicts = max(0, len(order_candidates) - len(final_or) + len(shop_candidates) - len(final_sr))
        raw_reward -= 0.3 * rejected_conflicts
        
        raw_reward += 1.0 * len(delivered)
        for r, orders in rider_asgn.items():
            if len(orders) >= 3:
                raw_reward += 0.3
                
        raw_reward -= 0.5 * len(undelivered)
        raw_reward -= 0.2 * len(idle_riders)
        
        if drills_so_far == 1 and not undelivered:
            raw_reward += 0.5
            
        normalized = (math.tanh(raw_reward / 10.0) + 1.0) / 2.0
        delivery_score = (len(delivered) / max(n_orders, 1)) * 0.45
        riders_saved = max(0, n_orders - len(tasks))
        efficiency_score = (riders_saved / max(n_riders, 1)) * 0.15
        drill_fact = max(0, 1.0 - (drills_so_far - 1.0) * 0.08) * 0.15
        reward_comp = normalized * 0.25
        episode_score = round(delivery_score + efficiency_score + drill_fact + reward_comp, 4)
        
        context["latest_score"] = episode_score

        _reward_log.append(raw_reward)
        
        orders_in_regions = sum(len(reg["members"]) for reg in final_or)
        if orders_in_regions > 0:
            delivered_in_regions = sum(1 for reg in final_or for o in reg["members"] if o in delivered)
            rate = delivered_in_regions / max(orders_in_regions, 1)
            old_rate = AGENT_MEMORY.get("region_success_rate", 0.0)
            AGENT_MEMORY["region_success_rate"] = old_rate * 0.8 + rate * 0.2
            save_agent_memory()
            
        return delivered, undelivered, rider_asgn, idle_riders, final_or, final_sr
    except Exception:
        return [], list(range(len(orders_xy))), {}, list(range(len(riders_xy))), [], []

def decide_difficulty(n_riders, abs_riders):
    try:
        if n_riders >= abs_riders:
            diff = "easy"
            score = 1.0
        elif n_riders >= abs_riders * 0.45:
            diff = "medium"
            score = n_riders / max(abs_riders, 1)
        elif n_riders >= abs_riders * 0.20:
            diff = "hard"
            score = n_riders / max(abs_riders, 1)
        else:
            diff = "super_hard"
            score = n_riders / max(abs_riders, 1)
        return diff, score
    except Exception:
        return "easy", 1.0

def update_agent_memory(difficulty, score):
    try:
        AGENT_MEMORY["total_runs"] = AGENT_MEMORY.get("total_runs", 0) + 1
        
        dh = AGENT_MEMORY.get("difficulty_history", {})
        if difficulty in dh:
            runs = dh[difficulty].get("runs", [])
            runs.append(score)
            if len(runs) > 50:
                runs = runs[-50:]
            dh[difficulty]["runs"] = runs
            dh[difficulty]["avg_score"] = sum(runs) / max(len(runs), 1)
            
        l10 = AGENT_MEMORY.get("last_10_scores", [])
        l10.append(score)
        if len(l10) > 10:
            l10.pop(0)
        AGENT_MEMORY["last_10_scores"] = l10
        
        if len(l10) >= 2:
            avg_last = sum(l10[:-1]) / max(len(l10)-1, 1)
            if score > avg_last:
                AGENT_MEMORY["improvement_count"] = AGENT_MEMORY.get("improvement_count", 0) + 1
            else:
                AGENT_MEMORY["regression_count"] = AGENT_MEMORY.get("regression_count", 0) + 1
                AGENT_MEMORY["last_regression_params"] = {"last_score": score, "difficulty": difficulty}
                
        if len(l10) >= 3:
            sr = AGENT_MEMORY.get("region_success_rate", 0.0)
            if sr < 0.6:
                AGENT_MEMORY["strategy"] = "conservative"
            elif sr > 0.85:
                AGENT_MEMORY["strategy"] = "aggressive"
            else:
                AGENT_MEMORY["strategy"] = "normal"
                
        save_agent_memory()
    except Exception:
        pass