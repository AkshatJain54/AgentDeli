import math
import random
import json
import os
import collections

# NOTE: app.py baseline_dist formula needs: 
# baseline_dist = n_orders * (W + H) / 4.0 * 1.5
# instead of n_riders * city_diag * 0.5

_last_breakdown = ""
_last_shop_to_orders = {}
_last_or_regions = []
_last_sr_regions = []
_last_delivered = []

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
    "radius_tolerance": 1.0,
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

def euclidean_km(p1, p2):
    try:
        if p1 == p2:
            return 0.0001
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
    except Exception:
        return 0.0001

def build_circular_regions(points_xy, radius, min_members=2):
    """
    points_xy: list of (x_km, y_km) tuples
    radius: float in km
    Returns list of candidate region dicts, NOT final selected regions.
    Each dict: {"cx": float, "cy": float, "radius": float, 
                "members": [sorted list of indices]}
    """
    try:
        effective_radius = radius * AGENT_MEMORY.get("radius_tolerance", 1.0)
        n = len(points_xy)
        if n < min_members:
            return []
        
        seen = {}  # frozenset -> best candidate
        
        for i in range(n):
            for j in range(i+1, n):
                xi, yi = points_xy[i]
                xj, yj = points_xy[j]
                dist_ij = euclidean_km(points_xy[i], points_xy[j])
                
                if dist_ij > 2.0 * effective_radius:
                    continue  # Cannot both fit in any circle of this radius
                
                # Try 5 candidate circle centers
                centers = [
                    (xi, yi),
                    (xj, yj),
                    ((xi+xj)/2.0, (yi+yj)/2.0),
                    (xi + 0.25*(xj-xi), yi + 0.25*(yj-yi)),
                    (xi + 0.75*(xj-xi), yi + 0.75*(yj-yi)),
                ]
                
                for cx, cy in centers:
                    members = frozenset(
                        k for k in range(n)
                        if euclidean_km(points_xy[k], (cx, cy)) <= effective_radius
                    )
                    if len(members) >= min_members:
                        if members not in seen:
                            seen[members] = {
                                "cx": cx, "cy": cy,
                                "radius": effective_radius,
                                "members": sorted(list(members))
                            }
                        # If same members seen before, keep the one
                        # whose center is closest to centroid of members
                        else:
                            existing = seen[members]
                            # compute centroid
                            pts = [points_xy[k] for k in members]
                            cen_x = sum(p[0] for p in pts) / max(1, len(pts))
                            cen_y = sum(p[1] for p in pts) / max(1, len(pts))
                            old_d = euclidean_km(
                                (existing["cx"], existing["cy"]), 
                                (cen_x, cen_y))
                            new_d = euclidean_km((cx, cy), (cen_x, cen_y))
                            if new_d < old_d:
                                seen[members] = {
                                    "cx": cx, "cy": cy,
                                    "radius": effective_radius,
                                    "members": sorted(list(members))
                                }
        
        return list(seen.values())
    
    except Exception:
        return []

def select_best_regions(candidates, n_points):
    """
    From candidates, greedily select non-overlapping regions
    that maximize coverage and minimize rider count.
    
    Primary sort: more members = better (descending)
    Secondary sort: smaller sum of pairwise distances = better (ascending)
    
    Returns: (selected_regions, solo_indices)
    """
    try:
        if not candidates:
            return [], list(range(n_points))
        
        # Sort by member count desc
        sorted_cands = sorted(candidates, 
                              key=lambda r: len(r["members"]), 
                              reverse=True)
        
        assigned = set()
        selected = []
        
        for candidate in sorted_cands:
            members_set = set(candidate["members"])
            if members_set & assigned:
                # Has overlap — check if remaining subset is valid
                remaining = members_set - assigned
                if len(remaining) >= 2:
                    # Keep the non-overlapping part if it still fits in radius
                    # (approximate: just accept it as smaller region)
                    selected.append({
                        "cx": candidate["cx"],
                        "cy": candidate["cy"],
                        "radius": candidate["radius"],
                        "members": sorted(list(remaining))
                    })
                    assigned |= remaining
                # else: discard
            else:
                selected.append(candidate)
                assigned |= members_set
        
        solo = [i for i in range(n_points) if i not in assigned]
        return selected, solo
    
    except Exception:
        return [], list(range(n_points))

def assign_shops_to_orders(n_orders, n_shops):
    """
    Randomly assign shops to orders.
    Every shop gets at least 1 order.
    Every order gets exactly 1 shop.
    Returns: {shop_idx: [list of order indices]}
    """
    try:
        shop_to_orders = {s: [] for s in range(n_shops)}
        
        # First: give each shop at least 1 order
        orders_list = list(range(n_orders))
        random.shuffle(orders_list)
        
        for s in range(n_shops):
            if orders_list:
                shop_to_orders[s].append(orders_list.pop())
        
        # Distribute remaining orders randomly
        for o in orders_list:
            s = random.randint(0, max(1, n_shops) - 1)
            shop_to_orders[s].append(o)
        
        return shop_to_orders
    except Exception:
        # Fallback: one-to-one as much as possible
        result = {}
        for s in range(n_shops):
            if s < n_orders:
                result[s] = [s]
            else:
                result[s] = [s % max(1, n_orders)]
        return result

def compute_absolute_riders(orders_xy, shops_xy, radius=1.0):
    """
    orders_xy, shops_xy: lists of (x_km, y_km) tuples
    radius: always 1.0 km for absolute calculation
    
    Returns: (abs_riders, or_regions, sr_regions, solo_orders, solo_shops)
    """
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        
        if n_orders == 0 or n_shops == 0:
            return 1, [], [], list(range(n_orders)), list(range(n_shops))
        
        # Step 1: Assign shops to orders (each shop serves >= 1 order,
        #         each order served by exactly 1 shop)
        shop_to_orders = assign_shops_to_orders(n_orders, n_shops)
        order_to_shop = {}
        for s, orders in shop_to_orders.items():
            for o in orders:
                order_to_shop[o] = s
        
        # Store in global so run_delivery_drill can use consistent state if needed
        global _last_shop_to_orders
        _last_shop_to_orders = shop_to_orders
        
        # Step 2: Build order region candidates
        order_candidates = build_circular_regions(orders_xy, radius, 
                                                   min_members=2)
        
        # Step 3: Build shop region candidates
        shop_candidates = build_circular_regions(shops_xy, radius, 
                                                  min_members=2)
        
        # Step 4: Select best order regions (no overlaps)
        or_regions, solo_orders = select_best_regions(
            order_candidates, n_orders)
        
        # Step 5: Validate and select shop regions
        # A shop region is valid only if its shops serve orders in 
        # the SAME order region (or all solo)
        valid_shop_candidates = []
        
        # Build lookup: which order region does each order belong to?
        order_to_region_idx = {}
        for r_idx, region in enumerate(or_regions):
            for o in region["members"]:
                order_to_region_idx[o] = r_idx
        # solo orders: order_to_region_idx[o] = -1
        for o in solo_orders:
            order_to_region_idx[o] = -1
        
        for sc in shop_candidates:
            shops_in_candidate = sc["members"]
            # Get all orders served by these shops
            orders_served = []
            for s in shops_in_candidate:
                orders_served.extend(shop_to_orders.get(s, []))
            
            if not orders_served:
                valid_shop_candidates.append(sc)
                continue
            
            # Check if all orders belong to same region
            region_indices = set(
                order_to_region_idx.get(o, -1) for o in orders_served)
            
            if len(region_indices) == 1:
                # All orders in same region (or all solo): VALID
                valid_shop_candidates.append(sc)
            # else: shops serve orders in different regions: INVALID, skip
        
        sr_regions, solo_shops = select_best_regions(
            valid_shop_candidates, n_shops)
        
        # Step 6: Count absolute riders (each connection line = 1 rider)
        abs_riders = 0
        breakdown = []
        
        # Build lookup: which shop region does each shop belong to?
        shop_to_region_idx = {}
        for r_idx, region in enumerate(sr_regions):
            for s in region["members"]:
                shop_to_region_idx[s] = r_idx
        for s in solo_shops:
            shop_to_region_idx[s] = -1
        
        processed_sr = set()  # track which shop regions already counted
        
        for s_idx in range(n_shops):
            sr_idx = shop_to_region_idx.get(s_idx, -1)
            
            if sr_idx >= 0:
                # Part of a shop region
                if sr_idx in processed_sr:
                    continue  # already counted this shop region
                processed_sr.add(sr_idx)
                
                sr = sr_regions[sr_idx]
                # Get all orders served by this shop region
                all_orders_in_sr = []
                for s in sr["members"]:
                    all_orders_in_sr.extend(shop_to_orders.get(s, []))
                
                # Group these orders by their order region
                or_groups = {}
                for o in all_orders_in_sr:
                    or_idx = order_to_region_idx.get(o, -1)
                    if or_idx not in or_groups:
                        or_groups[or_idx] = []
                    or_groups[or_idx].append(o)
                
                for or_idx, orders_in_group in or_groups.items():
                    abs_riders += 1
                    if or_idx >= 0:
                        or_members = or_regions[or_idx]["members"]
                        breakdown.append(
                            f"SR{sr_idx+1}(shops:{sr['members']})"
                            f"→OR{or_idx+1}(orders:{or_members})")
                    else:
                        breakdown.append(
                            f"SR{sr_idx+1}(shops:{sr['members']})"
                            f"→SoloOrders:{orders_in_group}")
            
            else:
                # Solo shop
                orders_for_shop = shop_to_orders.get(s_idx, [])
                
                # Group its orders by order region
                or_groups = {}
                for o in orders_for_shop:
                    or_idx = order_to_region_idx.get(o, -1)
                    if or_idx not in or_groups:
                        or_groups[or_idx] = []
                    or_groups[or_idx].append(o)
                
                for or_idx, orders_in_group in or_groups.items():
                    abs_riders += 1
                    if or_idx >= 0:
                        or_members = or_regions[or_idx]["members"]
                        breakdown.append(
                            f"Shop{s_idx+1}"
                            f"→OR{or_idx+1}(orders:{or_members})")
                    else:
                        breakdown.append(
                            f"Shop{s_idx+1}"
                            f"→Order{orders_in_group[0]+1}")
        
        abs_riders = max(abs_riders, 1)
        
        # Store breakdown in a global so app.py can access it
        global _last_breakdown
        _last_breakdown = " | ".join(breakdown[:10])  # limit length
        
        return abs_riders, or_regions, sr_regions, solo_orders, solo_shops
    
    except Exception as e:
        return 1, [], [], list(range(len(orders_xy))), list(range(len(shops_xy)))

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

def run_delivery_drill(orders_xy, shops_xy, riders_xy, radius, context):
    try:
        n_orders = len(orders_xy)
        n_shops = len(shops_xy)
        n_riders = len(riders_xy)
        
        if n_orders == 0 or n_shops == 0 or n_riders == 0:
            return [], list(range(n_orders)), {}, list(range(n_riders)), [], []

        # 1. Call assign_shops_to_orders 
        global _last_shop_to_orders
        if context and "shop_to_orders" in context:
            shop_to_orders = context["shop_to_orders"]
        elif _last_shop_to_orders:
            shop_to_orders = _last_shop_to_orders
        else:
            shop_to_orders = assign_shops_to_orders(n_orders, n_shops)
            _last_shop_to_orders = shop_to_orders

        order_to_shop = {}
        for s, orders in shop_to_orders.items():
            for o in orders:
                order_to_shop[o] = s

        # 2. Build order regions using build_circular_regions at difficulty radius
        order_candidates = build_circular_regions(orders_xy, radius, min_members=2)
        
        # 3. Build shop regions using build_circular_regions + validation at difficulty radius
        shop_candidates = build_circular_regions(shops_xy, radius, min_members=2)

        # 4. Use select_best_regions for both
        or_regions, solo_orders = select_best_regions(order_candidates, n_orders)
        
        order_to_region_idx = {}
        for r_idx, region in enumerate(or_regions):
            for o in region["members"]:
                order_to_region_idx[o] = r_idx
        for o in solo_orders:
            order_to_region_idx[o] = -1

        valid_shop_candidates = []
        for sc in shop_candidates:
            shops_in_candidate = sc["members"]
            orders_served = []
            for s in shops_in_candidate:
                orders_served.extend(shop_to_orders.get(s, []))

            if not orders_served:
                valid_shop_candidates.append(sc)
                continue

            region_indices = set(order_to_region_idx.get(o, -1) for o in orders_served)
            if len(region_indices) == 1:
                valid_shop_candidates.append(sc)

        sr_regions, solo_shops = select_best_regions(valid_shop_candidates, n_shops)

        # 5. Run rider allocation (dispute resolution algorithm already implemented)
        shop_to_region_idx = {}
        for r_idx, region in enumerate(sr_regions):
            for s in region["members"]:
                shop_to_region_idx[s] = r_idx
        for s in solo_shops:
            shop_to_region_idx[s] = -1

        # create tasks based on order groups
        tasks = []
        # for each shop region
        for sr_idx, sr in enumerate(sr_regions):
            all_orders_in_sr = []
            for s in sr["members"]:
                all_orders_in_sr.extend(shop_to_orders.get(s, []))
            
            or_groups = collections.defaultdict(list)
            for o in all_orders_in_sr:
                or_idx = order_to_region_idx.get(o, -1)
                or_groups[or_idx].append(o)
                
            for or_idx, ords in or_groups.items():
                pos = (sr["cx"], sr["cy"])
                tasks.append({
                    "pos": pos,
                    "shops": list(sr["members"]),
                    "orders": ords
                })

        # for solo shops
        for s in solo_shops:
            orders_for_shop = shop_to_orders.get(s, [])
            or_groups = collections.defaultdict(list)
            for o in orders_for_shop:
                or_idx = order_to_region_idx.get(o, -1)
                or_groups[or_idx].append(o)
                
            for or_idx, ords in or_groups.items():
                tasks.append({
                    "pos": shops_xy[s],
                    "shops": [s],
                    "orders": ords
                })

        # allocate riders to tasks (greedy closest first)
        unassigned_riders = list(range(n_riders))
        tasks_to_assign = list(tasks)
        rider_asgn = {}

        while tasks_to_assign and unassigned_riders:
            prefs = {}
            for idx, task in enumerate(tasks_to_assign):
                r_dists = [(r, euclidean_km(task["pos"], riders_xy[r])) for r in unassigned_riders]
                r_dists.sort(key=lambda x: x[1])
                prefs[idx] = [r for r, d in r_dists]
                
            claimed = collections.defaultdict(list)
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

        delivered = []
        for info in rider_asgn.values():
            delivered.extend(info["orders"])
        delivered = list(set(delivered))
        undelivered = [o for o in range(n_orders) if o not in delivered]
        idle_riders = [r for r in range(n_riders) if r not in rider_asgn]

        global _last_or_regions, _last_sr_regions, _last_delivered
        _last_or_regions = or_regions
        _last_sr_regions = sr_regions
        _last_delivered = delivered

        return (delivered, undelivered, rider_asgn, idle_riders, or_regions, sr_regions)

    except Exception:
        return ([], list(range(len(orders_xy))), {}, list(range(len(riders_xy))), [], [])

def update_agent_memory(difficulty, score):
    try:
        global _last_or_regions, _last_sr_regions, _last_delivered
        AGENT_MEMORY["total_runs"] = AGENT_MEMORY.get("total_runs", 0) + 1
        scores = AGENT_MEMORY.get("last_10_scores", [])
        scores.append(score)
        if len(scores) > 10:
            scores.pop(0)
        AGENT_MEMORY["last_10_scores"] = scores

        dh = AGENT_MEMORY.get("difficulty_history", {}).get(difficulty)
        if dh:
            runs = dh.get("runs", [])
            runs.append(score)
            if len(runs) > 20:
                runs.pop(0)
            dh["runs"] = runs
            dh["avg_score"] = sum(runs) / max(1, len(runs))
        
        if len(scores) >= 2:
            prev_avg = sum(scores[:-1]) / max(1, len(scores) - 1)
            if score > prev_avg:
                AGENT_MEMORY["improvement_count"] = AGENT_MEMORY.get("improvement_count", 0) + 1
            else:
                AGENT_MEMORY["regression_count"] = AGENT_MEMORY.get("regression_count", 0) + 1

        # REGION SUCCESS RATE
        total_regions_formed = len(_last_or_regions) + len(_last_sr_regions)
        
        # count of orders delivered that were in an order region
        delivered_set = set(_last_delivered)
        successful_region_deliveries = 0
        for r in _last_or_regions:
            for m in r["members"]:
                if m in delivered_set:
                    successful_region_deliveries += 1

        if total_regions_formed > 0:
            total_members = sum(len(r["members"]) for r in _last_or_regions)
            new_rate = successful_region_deliveries / max(1, total_members)
            old_rate = AGENT_MEMORY.get("region_success_rate", 0.0)
            total_runs = AGENT_MEMORY.get("total_runs", 1)
            AGENT_MEMORY["region_success_rate"] = (
                (old_rate * (total_runs-1) + new_rate) / max(1, total_runs)
            )

        # ADAPTIVE LEARNING
        if AGENT_MEMORY["total_runs"] % 3 == 0:
            reg_rate = AGENT_MEMORY.get("region_success_rate", 0.0)
            if reg_rate < 0.5:
                AGENT_MEMORY["radius_tolerance"] = min(1.3, AGENT_MEMORY.get("radius_tolerance", 1.0) + 0.05)
                AGENT_MEMORY["strategy"] = "normal"
            elif reg_rate > 0.85:
                AGENT_MEMORY["strategy"] = "aggressive"
            else:
                AGENT_MEMORY["strategy"] = "normal"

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