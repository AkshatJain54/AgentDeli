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
    try:
        REWARD_LOG["accumulated"] = 0.0
        REWARD_LOG["events"] = []
    except Exception: pass

def add_reward(val):
    try:
        REWARD_LOG["accumulated"] += val
    except Exception: pass

def euclidean_km(p1, p2):
    try:
        if p1 == p2:
            return 0.0
        from math import radians, sin, cos, sqrt, atan2
        R = 6371.0
        dlat = radians(p2[0] - p1[0])
        dlon = radians(p2[1] - p1[1])
        a = sin(dlat / 2)**2 + cos(radians(p1[0])) * cos(radians(p2[0])) * sin(dlon / 2)**2
        return R * 2 * atan2(sqrt(a), sqrt(1 - a))
    except Exception:
        return 0.0

def get_city_km_bounds(city_name):
    return (0.0, 10.0, 0.0, 10.0)

def generate_random_positions(n, city_name):
    bounds = get_city_km_bounds(city_name)
    out = []
    for _ in range(n):
        x = random.uniform(bounds[0], bounds[1])
        y = random.uniform(bounds[2], bounds[3])
        out.append((x, y))
    return out

def enforce_shop_assignment(n_orders, n_shops, existing_map=None):
    try:
        if existing_map is not None:
            valid = True
            shop_has_order = {s: False for s in range(n_shops)}
            for o in range(n_orders):
                if o not in existing_map:
                    valid = False
                    break
                s = existing_map[o]
                if s < 0 or s >= n_shops:
                    valid = False
                    break
                shop_has_order[s] = True
            
            if valid and all(shop_has_order.values()):
                return existing_map
                
        orders = list(range(n_orders))
        shops = list(range(n_shops))
        random.shuffle(orders)
        random.shuffle(shops)
        o2s = {}
        for i in range(n_shops):
            o2s[orders[i]] = shops[i]
        for i in range(n_shops, n_orders):
            o2s[orders[i]] = random.choice(shops)
        return o2s
    except Exception:
        return {i: i % n_shops for i in range(n_orders)}

def generate_candidates(points, radius_km):
    try:
        candidates = []
        n = len(points)
        if n > 80:
            assigned = set()
            for i in range(n):
                if i in assigned: continue
                members = [j for j in range(n) if euclidean_km(points[i], points[j]) <= radius_km + 1e-9]
                if len(members) >= 2:
                    candidates.append(members)
                    assigned.update(members)
            return candidates

        for i in range(n):
            members = [k for k in range(n) if euclidean_km(points[i], points[k]) <= radius_km + 1e-9]
            if len(members) >= 2:
                candidates.append(members)
                
        for i in range(n):
            for j in range(i+1, n):
                if euclidean_km(points[i], points[j]) <= 2 * radius_km + 1e-9:
                    cx = (points[i][0] + points[j][0]) / 2.0
                    cy = (points[i][1] + points[j][1]) / 2.0
                    members = [k for k in range(n) if euclidean_km((cx, cy), points[k]) <= radius_km + 1e-9]
                    if len(members) >= 2:
                        candidates.append(members)
                         
        unique_cands = []
        seen = set()
        for c in candidates:
            c.sort()
            t = tuple(c)
            if t not in seen:
                seen.add(t)
                unique_cands.append(c)
        return unique_cands
    except Exception:
        return []

def min_riders_to_cover(targets, candidates):
    try:
        if not targets: return 0
        count = 0
        remaining = set(targets)
        cands = [set(c) for c in candidates]
        while remaining:
            best_cand = None
            best_intersect = 0
            for c in cands:
                inter = remaining.intersection(c)
                if len(inter) > best_intersect:
                    best_intersect = len(inter)
                    best_cand = inter
            if best_intersect > 1:
                remaining -= best_cand
                count += 1
            else:
                count += len(remaining)
                break
        return count
    except Exception:
        return len(targets)

def internal_dist(members, points):
    try:
        d = 0.0
        for i in range(len(members)):
            for j in range(i+1, len(members)):
                d += euclidean_km(points[members[i]], points[members[j]])
        return d
    except Exception:
        return 0.0

def cross_validate(selected_order_regions, selected_shop_regions, o2s, orders_xy, radius_km):
    try:
        def fits_in_circle(members):
            if len(members) <= 1: return True
            for i in members:
                if all(euclidean_km(orders_xy[i], orders_xy[j]) <= radius_km + 1e-9 for j in members):
                    return True
            for i in members:
                for j in members:
                    cx = (orders_xy[i][0] + orders_xy[j][0]) / 2.0
                    cy = (orders_xy[i][1] + orders_xy[j][1]) / 2.0
                    if all(euclidean_km((cx, cy), orders_xy[k]) <= radius_km + 1e-9 for k in members):
                        return True
            return False

        merged = True
        while merged:
            merged = False
            o_reg_dict = {i: reg for i, reg in enumerate(selected_order_regions)}
            for sr in selected_shop_regions:
                served_ors = set()
                for s in sr:
                    for o, shop_id in o2s.items():
                        if shop_id == s:
                            for i, o_reg in o_reg_dict.items():
                                if o in o_reg:
                                    served_ors.add(i)
                                    break
                
                served_ors = list(served_ors)
                for i in range(len(served_ors)):
                    for j in range(i+1, len(served_ors)):
                        r1 = served_ors[i]
                        r2 = served_ors[j]
                        if r1 in o_reg_dict and r2 in o_reg_dict:
                            combo = list(set(o_reg_dict[r1]) | set(o_reg_dict[r2]))
                            if fits_in_circle(combo):
                                o_reg_dict[r1] = combo
                                del o_reg_dict[r2]
                                merged = True
                                break
                    if merged: break
                if merged: break
            if merged:
                selected_order_regions = list(o_reg_dict.values())
        return selected_order_regions
    except Exception:
        return selected_order_regions

def format_regions(regions, points, radius_km):
    try:
        out = []
        for reg in regions:
            if len(reg) >= 2:
                cx = sum(points[m][0] for m in reg) / len(reg)
                cy = sum(points[m][1] for m in reg) / len(reg)
                out.append({
                    "cx": cx,
                    "cy": cy,
                    "radius": radius_km,
                    "members": sorted(list(reg))
                })
        return out
    except Exception:
        return []

def build_regions(orders_xy, shops_xy, radius_km, o2s):
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        
        # ---- SHOP REGIONS ----
        shop_cands = generate_candidates(shops_xy, radius_km)
        scored_shop_cands = []
        for c in shop_cands:
            dist = internal_dist(c, shops_xy)
            scored_shop_cands.append({
                "members": c,
                "score": len(c),
                "size": len(c),
                "dist": dist
            })
        scored_shop_cands.sort(key=lambda x: (x["score"], x["size"], -x["dist"]), reverse=True)
        
        selected_s = []
        covered_s = set()
        for c in scored_shop_cands:
            mems = c["members"]
            if not any(m in covered_s for m in mems):
                selected_s.append(mems)
                covered_s.update(mems)
                
        sr_regions = format_regions(selected_s, shops_xy, radius_km)
        
        s2sr = {}
        for idx, sr in enumerate(sr_regions):
            for s in sr["members"]:
                s2sr[s] = idx

        # ---- ORDER REGIONS ----
        try:
            from math import radians, sin, cos, sqrt, atan2
            def haversine(lat1, lon1, lat2, lon2):
                R = 6371.0
                dlat = radians(lat2 - lat1)
                dlon = radians(lon2 - lon1)
                a = sin(dlat / 2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2)**2
                return R * 2 * atan2(sqrt(a), sqrt(1 - a))
                
            order_cands_lists = []
            n_o = len(orders_xy)
            
            for i in range(n_o):
                cx, cy = orders_xy[i]
                members = []
                for k in range(n_o):
                    if haversine(cx, cy, orders_xy[k][0], orders_xy[k][1]) <= radius_km + 1e-9:
                        members.append(k)
                if len(members) >= 2:
                    order_cands_lists.append(members)
                    
            for i in range(n_o):
                for j in range(i+1, n_o):
                    if haversine(orders_xy[i][0], orders_xy[i][1], orders_xy[j][0], orders_xy[j][1]) <= 2 * radius_km + 1e-9:
                        cx = (orders_xy[i][0] + orders_xy[j][0]) / 2.0
                        cy = (orders_xy[i][1] + orders_xy[j][1]) / 2.0
                        members = []
                        for k in range(n_o):
                            if haversine(cx, cy, orders_xy[k][0], orders_xy[k][1]) <= radius_km + 1e-9:
                                members.append(k)
                        if len(members) >= 2:
                            order_cands_lists.append(members)
                            
            order_cands = []
            seen = set()
            for c in order_cands_lists:
                c_sorted = tuple(sorted(c))
                if c_sorted not in seen:
                    seen.add(c_sorted)
                    order_cands.append(list(c_sorted))
                    
            scored_order_cands = []
            for c in order_cands:
                source_shops = [o2s.get(o) for o in c if o in o2s]
                
                distinct_sources = set()
                for s in source_shops:
                    if s in s2sr:
                        distinct_sources.add(f"sr_{s2sr[s]}")
                    else:
                        distinct_sources.add(f"solo_{s}")
                        
                if len(distinct_sources) == 1 and list(distinct_sources)[0].startswith("sr_"):
                    score = len(c) - 1
                else:
                    score = len(c) - len(distinct_sources)
                    
                dist = 0.0
                for idx_1 in range(len(c)):
                    for idx_2 in range(idx_1+1, len(c)):
                        dist += haversine(orders_xy[c[idx_1]][0], orders_xy[c[idx_1]][1], 
                                          orders_xy[c[idx_2]][0], orders_xy[c[idx_2]][1])
                
                scored_order_cands.append({
                    "members": c,
                    "score": score,
                    "size": len(c),
                    "dist": dist
                })
                
            scored_order_cands.sort(key=lambda x: (x["score"], x["size"], -x["dist"]), reverse=True)
            
            covered_o = set()
            selected_order_regions = []
            for c_dict in scored_order_cands:
                c = c_dict["members"]
                if not any(m in covered_o for m in c):
                    selected_order_regions.append(c)
                    covered_o.update(c)
                    
            or_regions = format_regions(selected_order_regions, orders_xy, radius_km)
        except Exception:
            or_regions = []
            covered_o = set()
        
        solo_orders = [i for i in range(n_orders) if i not in covered_o]
        solo_shops = [i for i in range(n_shops) if i not in covered_s]
        
        return or_regions, sr_regions, solo_orders, solo_shops
    except Exception:
        return [], [], list(range(len(orders_xy))), list(range(len(shops_xy)))

def build_circular_regions(points, radius_km):
    try:
        from math import radians, sin, cos, sqrt, atan2
        def haversine(lat1, lon1, lat2, lon2):
            R_earth = 6371
            dlat = radians(lat2 - lat1)
            dlon = radians(lon2 - lon1)
            a = (sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2)
            return R_earth * 2 * atan2(sqrt(a), sqrt(1 - a))
            
        n = len(points)
        cands = []
        for i in range(n):
            cx, cy = points[i]
            members = [k for k in range(n) if haversine(cx, cy, points[k][0], points[k][1]) <= radius_km + 1e-9]
            if len(members) >= 2:
                cands.append(members)
                
        for i in range(n):
            for j in range(i+1, n):
                if haversine(points[i][0], points[i][1], points[j][0], points[j][1]) <= 2 * radius_km + 1e-9:
                    cx = (points[i][0] + points[j][0]) / 2.0
                    cy = (points[i][1] + points[j][1]) / 2.0
                    members = [k for k in range(n) if haversine(cx, cy, points[k][0], points[k][1]) <= radius_km + 1e-9]
                    if len(members) >= 2:
                        cands.append(members)
                        
        seen = set()
        unique = []
        for c in cands:
            sc = tuple(sorted(c))
            if sc not in seen:
                seen.add(sc)
                unique.append(list(sc))
                
        unique.sort(key=len, reverse=True)
        covered = set()
        sel = []
        for c in unique:
            if not any(m in covered for m in c):
                sel.append(c)
                covered.update(c)
                
        out = []
        for i, reg in enumerate(sel):
            cx = sum(points[m][0] for m in reg) / len(reg)
            cy = sum(points[m][1] for m in reg) / len(reg)
            dist = 0.0
            for idx_1 in range(len(reg)):
                for idx_2 in range(idx_1+1, len(reg)):
                    dist += haversine(points[reg[idx_1]][0], points[reg[idx_1]][1], 
                                      points[reg[idx_2]][0], points[reg[idx_2]][1])
            out.append({
                "id": f"reg_{i}",
                "cx": cx,
                "cy": cy,
                "radius": radius_km,
                "members": sorted(list(reg)),
                "internal_dist": dist
            })
        return out
    except Exception:
        return []

def build_order_regions(order_points, order_to_shop, shop_regions, R_km):
    try:
        from math import radians, sin, cos, sqrt, atan2
        import itertools

        N = len(order_points)
        if N < 2:
            return []

        # --- Build shop → region_id lookup ---
        shop_to_rid = {}
        for rid, region in enumerate(shop_regions):
            for s in region:
                shop_to_rid[s] = rid
        # Shops not in any region get solo IDs starting at 10000
        solo_offset = 10000
        for oi in range(N):
            s = order_to_shop.get(oi)
            if s is not None and s not in shop_to_rid:
                shop_to_rid[s] = solo_offset + s

        def hav(lat1, lon1, lat2, lon2):
            R_e = 6371.0
            dlat = radians(lat2-lat1); dlon = radians(lon2-lon1)
            a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
            return R_e * 2 * atan2(sqrt(a), sqrt(1-a))

        # --- STEP 1: Generate candidate circle centers ---
        centers = []
        for i in range(N):
            centers.append((order_points[i][0], order_points[i][1]))
        for i in range(N):
            for j in range(i+1, N):
                d = hav(order_points[i][0], order_points[i][1],
                        order_points[j][0], order_points[j][1])
                if d <= 2 * R_km:
                    mid_lat = (order_points[i][0] + order_points[j][0]) / 2.0
                    mid_lon = (order_points[i][1] + order_points[j][1]) / 2.0
                    centers.append((mid_lat, mid_lon))

        # --- STEP 2: For each center find members, discard if <2 ---
        candidates = []
        seen_members = set()
        for clat, clon in centers:
            members = []
            for i in range(N):
                d = hav(clat, clon,
                        order_points[i][0], order_points[i][1])
                if d <= R_km:
                    members.append(i)
            if len(members) < 2:
                continue
            key = frozenset(members)
            if key in seen_members:
                continue
            seen_members.add(key)

            # Score: len(members) - distinct_shop_sources
            source_ids = []
            for m in members:
                s = order_to_shop.get(m)
                source_ids.append(shop_to_rid.get(s, solo_offset + (s if s is not None else 99999)))
            distinct_sources = len(set(source_ids))
            score = len(members) - distinct_sources

            # Compactness: sum of pairwise distances (lower = better)
            compactness = 0.0
            for a in range(len(members)):
                for b in range(a+1, len(members)):
                    compactness += hav(
                        order_points[members[a]][0], order_points[members[a]][1],
                        order_points[members[b]][0], order_points[members[b]][1]
                    )

            candidates.append({
                'members': members,
                'score': score,
                'size': len(members),
                'compactness': compactness
            })

        # --- STEP 3: Sort: score DESC, size DESC, compactness ASC ---
        candidates.sort(key=lambda c: (-c['score'], -c['size'], c['compactness']))

        # --- STEP 4: Greedy non-overlapping selection ---
        covered = set()
        selected = []
        for cand in candidates:
            if any(m in covered for m in cand['members']):
                continue
            members = cand['members']
            centroid_lat = sum(order_points[m][0] for m in members) / len(members)
            centroid_lon = sum(order_points[m][1] for m in members) / len(members)
            selected.append({
                'members': members,
                'cx': centroid_lat,
                'cy': centroid_lon
            })
            covered.update(members)

        return selected

    except Exception:
        return []

def draw_order_regions(folium_map, order_regions, R_km):
    try:
        if folium_map is None:
            return
        import folium as _folium
        for region in order_regions:
            _folium.Circle(
                location=[region['cx'], region['cy']],
                radius=R_km * 1000,
                color='blue',
                dash_array='10',
                fill=False,
                weight=2,
                tooltip=f"Order Region ({len(region['members'])} orders)"
            ).add_to(folium_map)
    except Exception:
        pass
def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    global LAST_BREAKDOWN_STRING, SHARED_O2S_MAP
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        o2s = enforce_shop_assignment(n_orders, n_shops, SHARED_O2S_MAP)
        SHARED_O2S_MAP = o2s
        
        or_regions, sr_regions, solo_orders, solo_shops = build_regions(orders_xy, shops_xy, 1.0, o2s)
        
        shop_regions_sets = [set(sr["members"]) for sr in sr_regions]
        or_regions = build_order_regions(orders_xy, o2s, shop_regions_sets, 1.0)
        try:
            abs_map = globals().get("abs_map")
            draw_order_regions(abs_map, or_regions, R_km=1.0)
        except Exception:
            pass
        
        o2or = {}
        for i, reg in enumerate(or_regions):
            for o in reg["members"]:
                o2or[o] = i
                
        absolute_riders = 0
        desc = []
        
        for sr in sr_regions:
            destinations = set()
            for s in sr["members"]:
                oserved = [o for o, shp in o2s.items() if shp == s]
                for o in oserved:
                    destinations.add(o2or.get(o, f"solo_{o}"))
            absolute_riders += len(destinations)
            desc.append(f"SR({sr['members']})->{len(destinations)}d")
            
        for s in solo_shops:
            destinations = set()
            oserved = [o for o, shp in o2s.items() if shp == s]
            for o in oserved:
                destinations.add(o2or.get(o, f"solo_{o}"))
            absolute_riders += len(destinations)
            desc.append(f"SoloS({s})->{len(destinations)}d")
            
        LAST_BREAKDOWN_STRING = " | ".join(desc) if desc else "No connections"
        return (max(1, absolute_riders), or_regions, sr_regions, solo_orders, solo_shops)
    except Exception as e:
        LAST_BREAKDOWN_STRING = f"Error: {e}"
        return (1, [], [], [], [])

def decide_difficulty(n_riders, absolute_riders):
    try:
        ur = float(n_riders)
        ar = float(max(1, absolute_riders))
        if ur >= ar: return ("easy", 1.0)
        elif ar * 0.45 <= ur < ar: return ("medium", 1.5)
        elif ar * 0.20 <= ur < ar * 0.45: return ("hard", 2.0)
        else: return ("super_hard", 2.5)
    except Exception:
        return ("easy", 1.0)

def assign_riders(delivery_tasks, riders_xy, radius_km):
    try:
        unassigned_riders = list(range(len(riders_xy)))
        tasks_to_assign = list(delivery_tasks)
        rider_asgn = {}

        while tasks_to_assign and unassigned_riders:
            prefs = {}
            for idx, task in enumerate(tasks_to_assign):
                r_dists = [(r, euclidean_km(task["pos"], riders_xy[r])) for r in unassigned_riders]
                r_dists.sort(key=lambda x: x[1])
                prefs[idx] = [r for r, d in r_dists]
                
            claimed = defaultdict(list)
            for idx in range(len(tasks_to_assign)):
                if prefs[idx]:
                    claimed[prefs[idx][0]].append(idx)
                    
            if not claimed: break
            
            assigned_this_round = set()
            
            for rider, requesters in claimed.items():
                if len(requesters) == 1:
                    winner = requesters[0]
                else:
                    def worst_next_dist(idx):
                        p = prefs[idx]
                        if len(p) > 1:
                            return euclidean_km(tasks_to_assign[idx]["pos"], riders_xy[p[1]])
                        return float('inf')
                    winner = max(requesters, key=worst_next_dist)
                    
                task = tasks_to_assign[winner]
                rider_asgn[rider] = {
                    "shops": task["shops"],
                    "orders": task["orders"],
                    "pos": task["pos"]
                }
                assigned_this_round.add(winner)
                unassigned_riders.remove(rider)
                
            tasks_to_assign = [t for i, t in enumerate(tasks_to_assign) if i not in assigned_this_round]
            
        return rider_asgn
    except Exception:
        return {}

def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        
        o2s_map = context.get("o2s_map", {})
        if not o2s_map:
            o2s = enforce_shop_assignment(n_orders, n_shops, None)
        else:
            o2s = o2s_map
            
        or_regions, sr_regions, solo_orders, solo_shops = build_regions(orders_xy, shops_xy, radius, o2s)
        
        shop_regions_sets = [set(sr["members"]) for sr in sr_regions]
        or_regions = build_order_regions(orders_xy, o2s, shop_regions_sets, radius)
        try:
            drill_map = globals().get("drill_map")
            draw_order_regions(drill_map, or_regions, R_km=radius)
        except Exception:
            pass
        
        o2or = {}
        for i, reg in enumerate(or_regions):
            for o in reg["members"]:
                o2or[o] = i
                
        delivery_tasks = []
        for sr in sr_regions:
            dest_map = defaultdict(list)
            for s in sr["members"]:
                oserved = [o for o, shp in o2s.items() if shp == s]
                for o in oserved:
                    # check if the order exists in current orders_xy
                    if o < n_orders:
                        dest_map[o2or.get(o, f"solo_{o}")].append(o)
            for dest, ords in dest_map.items():
                if ords:
                    delivery_tasks.append({
                        "pos": (sr["cx"], sr["cy"]),
                        "shops": list(sr["members"]),
                        "orders": ords
                    })
                
        for s in solo_shops:
            dest_map = defaultdict(list)
            oserved = [o for o, shp in o2s.items() if shp == s]
            for o in oserved:
                if o < n_orders:
                    dest_map[o2or.get(o, f"solo_{o}")].append(o)
            for dest, ords in dest_map.items():
                if ords:
                    delivery_tasks.append({
                        "pos": shops_xy[s],
                        "shops": [s],
                        "orders": ords
                    })
                
        rider_asgn = assign_riders(delivery_tasks, riders_xy, radius)
        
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