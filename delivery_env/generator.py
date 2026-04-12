"""
generator.py - Correct Region Building & Agent Logic
"""
import math
import random

CITY_BOUNDS = {
    "Indore":    (22.60, 22.85, 75.75, 76.05),
    "Mumbai":    (18.85, 19.30, 72.75, 73.05),
    "Delhi":     (28.40, 28.90, 76.80, 77.40),
    "Bengaluru": (12.82, 13.18, 77.45, 77.75),
    "Chennai":   (12.90, 13.20, 80.15, 80.35),
    "Hyderabad": (17.25, 17.55, 78.35, 78.65),
    "Kolkata":   (22.40, 22.70, 88.25, 88.55),
}

DIFFICULTY_HISTORY = {
    "easy": [],
    "medium": [],
    "hard": [],
    "super_hard": []
}

ADAPTIVE_THRESHOLDS = {
    "easy_min": 1.0,
    "medium_min": 0.45,
    "hard_min": 0.20
}

REWARD_LOG = {
    "accumulated": 0.0
}

def reset_rewards():
    REWARD_LOG["accumulated"] = 0.0
    
def add_reward(val):
    REWARD_LOG["accumulated"] += val

def get_city_km_bounds(city):
    b = CITY_BOUNDS.get(city, CITY_BOUNDS["Indore"])
    lat_mid = (b[0] + b[1]) / 2
    width  = (b[3] - b[2]) * 111.0 * math.cos(math.radians(lat_mid))
    height = (b[1] - b[0]) * 111.0
    return {"width": round(width, 2), "height": round(height, 2)}

def generate_random_positions(n, city):
    b = get_city_km_bounds(city)
    W, H = b["width"], b["height"]
    return [(round(random.uniform(0.5, W - 0.5), 3),
             round(random.uniform(0.5, H - 0.5), 3)) for _ in range(n)]

def euclidean_km(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def build_circular_regions(positions, radius, min_size=2):
    n = len(positions)
    candidates = []
    for i in range(n):
        centers = [positions[i]]
        for j in range(n):
            if i != j:
                d = euclidean_km(positions[i], positions[j])
                if d <= 2 * radius:
                    mx = (positions[i][0] + positions[j][0]) / 2.0
                    my = (positions[i][1] + positions[j][1]) / 2.0
                    centers.append((mx, my))
                    
        best_cand = None
        best_count = -1
        best_int_dist = float('inf')
        
        for cx, cy in centers:
            members = []
            for k in range(n):
                if euclidean_km((cx, cy), positions[k]) <= radius:
                    members.append(k)
            count = len(members)
            if count >= min_size:
                int_dist = 0.0
                for idx1 in range(count):
                    for idx2 in range(idx1+1, count):
                        int_dist += euclidean_km(positions[members[idx1]], positions[members[idx2]])
                
                if count > best_count or (count == best_count and int_dist < best_int_dist):
                    best_count = count
                    best_int_dist = int_dist
                    best_cand = {"cx": cx, "cy": cy, "members": sorted(members), "internal_dist": int_dist}
        
        if best_cand is not None:
            if not any(c["members"] == best_cand["members"] for c in candidates):
                candidates.append(best_cand)
    return candidates

def resolve_regions_fallback(order_positions, shop_positions, local_o2s_map):
    edges = []
    for o_idx in range(len(order_positions)):
        s_idx = local_o2s_map.get(o_idx, 0)
        edges.append({
            "type": "SOLO_SOLO", "shops": [s_idx], "orders": [o_idx],
            "cx": shop_positions[s_idx][0] if s_idx < len(shop_positions) else 0,
            "cy": shop_positions[s_idx][1] if s_idx < len(shop_positions) else 0,
            "n_orders": 1
        })
    return edges, [], []

def resolve_regions(order_positions, shop_positions, radius, local_o2s_map, is_drill=True):
    try:
        cors = build_circular_regions(order_positions, radius, min_size=2)
        csrs = build_circular_regions(shop_positions, radius, min_size=2)
        
        s2o = {}
        for o, s in local_o2s_map.items():
            if s not in s2o: s2o[s] = []
            s2o[s].append(o)
            
        csr_candidates = []
        for s_idx, csr in enumerate(csrs):
            orders_served = set()
            for shop in csr["members"]:
                orders_served.update(s2o.get(shop, []))
                
            matched_cors = []
            for o_idx, cor in enumerate(cors):
                if orders_served.issubset(set(cor["members"])):
                    matched_cors.append(o_idx)
                    
            if matched_cors:
                for c in matched_cors:
                    csr_candidates.append({
                        "type": "CSR_COR",
                        "csr": csr, "cor": cors[c],
                        "score": len(cors[c]["members"]) * 10 + len(csr["members"])
                    })
            elif len(orders_served) == 1:
                solo_o = list(orders_served)[0]
                csr_candidates.append({
                    "type": "CSR_SOLO",
                    "csr": csr, "solo_o": solo_o,
                    "score": 1 * 10 + len(csr["members"])
                })

        def csr_sort_key(c):
            if c["type"] == "CSR_COR":
                return (-c["score"], c["csr"]["internal_dist"] + c["cor"]["internal_dist"])
            return (-c["score"], c["csr"]["internal_dist"])

        csr_candidates.sort(key=csr_sort_key)
        
        selected_orders = set()
        selected_shops = set()
        final_csr_cor = []
        final_csr_solo = []
        
        formed_csrs = 0
        for cand in csr_candidates:
            csr_shops = set(cand["csr"]["members"])
            if csr_shops.intersection(selected_shops): continue
            
            if cand["type"] == "CSR_COR":
                cor_orders = set(cand["cor"]["members"])
                if cor_orders.intersection(selected_orders): continue
                selected_shops.update(csr_shops)
                selected_orders.update(cor_orders)
                final_csr_cor.append(cand)
                formed_csrs += 1
                if is_drill:
                    add_reward(0.5) 
                    add_reward(0.1 * max(0, len(csr_shops) - 2))
                    add_reward(0.5) 
                    add_reward(0.1 * max(0, len(cor_orders) - 2))
            else:
                solo_o = cand["solo_o"]
                if solo_o in selected_orders: continue
                selected_shops.update(csr_shops)
                selected_orders.add(solo_o)
                final_csr_solo.append(cand)
                formed_csrs += 1
                if is_drill:
                    add_reward(0.5)
                    add_reward(0.1 * max(0, len(csr_shops) - 2))

        if is_drill:
            rejected_csrs = len(csrs) - formed_csrs
            add_reward(-0.3 * rejected_csrs)
            
        remaining_cors = []
        for cor in cors:
            cor_orders = set(cor["members"])
            if not cor_orders.intersection(selected_orders):
                remaining_cors.append(cor)
                
        remaining_cors.sort(key=lambda x: (-len(x["members"]), x["internal_dist"]))
        
        final_cors = []
        formed_cors_count = len(final_csr_cor)
        for cor in remaining_cors:
            cor_orders = set(cor["members"])
            if not cor_orders.intersection(selected_orders):
                selected_orders.update(cor_orders)
                final_cors.append(cor)
                formed_cors_count += 1
                if is_drill:
                    add_reward(0.5)
                    add_reward(0.1 * max(0, len(cor_orders) - 2))
                    
        if is_drill:
            rejected_cors = len(cors) - formed_cors_count
            add_reward(-0.3 * rejected_cors)
            
        final_solo_orders = [i for i in range(len(order_positions)) if i not in selected_orders]
        final_solo_shops = [i for i in range(len(shop_positions)) if i not in selected_shops]
        
        if is_drill:
            add_reward(-0.1 * len(final_solo_orders))
            add_reward(-0.1 * len(final_solo_shops))
            
        edges = []
        or_regs = []
        sr_regs = []
        
        for f in final_csr_cor:
            edges.append({
                "type": "CSR_COR",
                "shops": f["csr"]["members"],
                "orders": f["cor"]["members"],
                "cx": f["csr"]["cx"], "cy": f["csr"]["cy"],
                "n_orders": len(f["cor"]["members"])
            })
            or_regs.append(f["cor"])
            sr_regs.append(f["csr"])
            
        for f in final_csr_solo:
            edges.append({
                "type": "CSR_SOLO",
                "shops": f["csr"]["members"],
                "orders": [f["solo_o"]],
                "cx": f["csr"]["cx"], "cy": f["csr"]["cy"],
                "n_orders": 1
            })
            sr_regs.append(f["csr"])
            
        for cor in final_cors:
            cor_orders = set(cor["members"])
            or_regs.append(cor)
            for s in final_solo_shops:
                served = set(s2o.get(s, []))
                overlap = served.intersection(cor_orders)
                if overlap:
                    edges.append({
                        "type": "SOLO_COR",
                        "shops": [s],
                        "orders": list(overlap),
                        "cx": shop_positions[s][0], "cy": shop_positions[s][1],
                        "n_orders": len(overlap)
                    })
                    
        for o in final_solo_orders:
            for s in final_solo_shops:
                served = set(s2o.get(s, []))
                if o in served:
                    edges.append({
                        "type": "SOLO_SOLO",
                        "shops": [s],
                        "orders": [o],
                        "cx": shop_positions[s][0], "cy": shop_positions[s][1],
                        "n_orders": 1
                    })
                    
        return edges, or_regs, sr_regs
    except Exception as e:
        print(f"Region generation error: {e}")
        return resolve_regions_fallback(order_positions, shop_positions, local_o2s_map)

def compute_absolute_riders(order_positions, shop_positions, o2s_map, radius=1.0):
    try:
        edges, _, _ = resolve_regions(order_positions, shop_positions, radius, o2s_map, is_drill=False)
        return len(edges)
    except Exception as e:
        return max(1, len(order_positions))

def decide_difficulty(n_riders, absolute_riders):
    if absolute_riders <= 0:
        return "easy", 1.0
    ratio = n_riders / absolute_riders
    e_min = ADAPTIVE_THRESHOLDS["easy_min"]
    m_min = ADAPTIVE_THRESHOLDS["medium_min"]
    h_min = ADAPTIVE_THRESHOLDS["hard_min"]
    
    if ratio >= e_min: return "easy", 1.0
    elif ratio >= m_min: return "medium", 1.5
    elif ratio >= h_min: return "hard", 2.0
    else: return "super_hard", 2.5

def update_difficulty_history(difficulty, score):
    DIFFICULTY_HISTORY[difficulty].append(score)
    if len(DIFFICULTY_HISTORY[difficulty]) > 5:
        DIFFICULTY_HISTORY[difficulty].pop(0)
        
    if len(DIFFICULTY_HISTORY[difficulty]) == 5:
        avg = sum(DIFFICULTY_HISTORY[difficulty]) / 5.0
        if difficulty == "easy" and avg > 0.90:
            ADAPTIVE_THRESHOLDS["easy_min"] = min(2.0, ADAPTIVE_THRESHOLDS["easy_min"] + 0.10)
        elif difficulty == "easy" and avg < 0.50:
            ADAPTIVE_THRESHOLDS["easy_min"] = max(1.0, ADAPTIVE_THRESHOLDS["easy_min"] - 0.05)
            
        if difficulty == "medium" and avg < 0.50:
            ADAPTIVE_THRESHOLDS["medium_min"] = max(0.20, ADAPTIVE_THRESHOLDS["medium_min"] - 0.05)
        elif difficulty == "medium" and avg > 0.90:
            ADAPTIVE_THRESHOLDS["medium_min"] = min(0.95, ADAPTIVE_THRESHOLDS["medium_min"] + 0.05)
            
        if difficulty == "hard" and avg < 0.50:
            ADAPTIVE_THRESHOLDS["hard_min"] = max(0.05, ADAPTIVE_THRESHOLDS["hard_min"] - 0.05)
        elif difficulty == "hard" and avg > 0.90:
            ADAPTIVE_THRESHOLDS["hard_min"] = min(0.40, ADAPTIVE_THRESHOLDS["hard_min"] + 0.05)

def run_delivery_drill(order_positions, shop_positions, rider_positions, radius, o2s_map, drill_num):
    try:
        edges, or_regs, sr_regs = resolve_regions(order_positions, shop_positions, radius, o2s_map, is_drill=True)
        edges.sort(key=lambda e: -e["n_orders"])
        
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
            add_reward(0.3)
        if not idle_riders:
            add_reward(0.1)
            
        return delivered, undelivered, rider_assignments, idle_riders, or_regs, sr_regs, REWARD_LOG["accumulated"]
    except Exception as e:
        print("Fallback in run_delivery_drill due to error:", e)
        return [], list(range(len(order_positions))), {}, list(range(len(rider_positions))), [], [], REWARD_LOG["accumulated"]