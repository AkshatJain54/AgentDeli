"""
generator.py - Correct region building logic as per AgentDeli PDFs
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

def build_circular_regions(positions, radius):
    """
    PDF logic:
    1. Find entity with most neighbors within radius -> seed
    2. Collect all within radius of seed -> compute centroid
    3. All within radius of centroid = region members
    4. Repeat for unassigned
    Tie: less internal distance wins
    """
    n = len(positions)
    if n == 0:
        return []

    unassigned = list(range(n))
    regions = []
    region_id = 0

    while unassigned:
        if len(unassigned) == 1:
            idx = unassigned[0]
            regions.append({
                "id": f"r{region_id}",
                "cx": positions[idx][0], "cy": positions[idx][1],
                "radius": radius, "members": [idx], "internal_dist": 0.0
            })
            region_id += 1
            break

        best_seed = None
        best_count = -1
        best_dist = float('inf')

        for i in unassigned:
            neighbors = [j for j in unassigned if i != j and
                        euclidean_km(positions[i], positions[j]) <= radius]
            count = len(neighbors)
            total_d = sum(euclidean_km(positions[i], positions[j]) for j in neighbors)
            if count > best_count or (count == best_count and total_d < best_dist):
                best_count = count
                best_dist = total_d
                best_seed = i

        seed = best_seed
        seed_neighbors = [j for j in unassigned if seed != j and
                         euclidean_km(positions[seed], positions[j]) <= radius]
        group = [seed] + seed_neighbors

        cx = sum(positions[k][0] for k in group) / len(group)
        cy = sum(positions[k][1] for k in group) / len(group)

        members = [k for k in unassigned if euclidean_km((cx, cy), positions[k]) <= radius]
        if not members:
            members = [seed]

        cx = sum(positions[k][0] for k in members) / len(members)
        cy = sum(positions[k][1] for k in members) / len(members)

        internal_dist = 0.0
        for i in range(len(members)):
            for j in range(i+1, len(members)):
                internal_dist += euclidean_km(positions[members[i]], positions[members[j]])

        regions.append({
            "id": f"r{region_id}", "cx": cx, "cy": cy,
            "radius": radius, "members": list(members), "internal_dist": internal_dist
        })
        region_id += 1

        for m in members:
            if m in unassigned:
                unassigned.remove(m)

    return regions

def compute_absolute_riders(order_positions, shop_positions, radius=1.0):
    """
    Compute absolute minimum riders. Always 1km radius per PDF.
    """
    order_regions = build_circular_regions(order_positions, radius)
    shop_regions = build_circular_regions(shop_positions, radius)

    matched_pairs = []
    used_order_ids = set()
    used_shop_ids = set()

    sorted_sr = sorted(shop_regions, key=lambda r: (-len(r["members"]), r["internal_dist"]))

    for sr in sorted_sr:
        if set(sr["members"]).issubset(used_shop_ids):
            continue
        best_or = None
        best_score = -1
        for or_ in order_regions:
            if or_["id"] in used_order_ids:
                continue
            overlap = sum(1 for si in sr["members"] for oi in or_["members"]
                         if euclidean_km(shop_positions[si], order_positions[oi]) <= radius * 3)
            score = overlap * 1000 - or_["internal_dist"]
            if score > best_score:
                best_score = score
                best_or = or_

        if best_or is not None and best_score > 0:
            matched_pairs.append((sr, best_or))
            used_order_ids.add(best_or["id"])
            for sid in sr["members"]:
                used_shop_ids.add(sid)

    absolute_riders = len(matched_pairs)
    used_sr_ids = {sr["id"] for sr, _ in matched_pairs}
    isolated_shop_regions = [sr for sr in shop_regions if sr["id"] not in used_sr_ids]
    for sr in isolated_shop_regions:
        absolute_riders += 1

    return absolute_riders, order_regions, shop_regions, matched_pairs, isolated_shop_regions

def decide_difficulty(n_riders, absolute_riders):
    if absolute_riders == 0:
        return "easy", 1.0
    ratio = n_riders / absolute_riders
    if ratio >= 1.0:
        return "easy", 1.0
    elif ratio >= 0.45:
        return "medium", 1.5
    elif ratio >= 0.20:
        return "hard", 2.0
    else:
        return "super_hard", 2.5

def run_delivery_drill(order_positions, shop_positions, rider_positions,
                       radius, order_to_shop_map):
    """
    Run one drill:
    1. Build regions with difficulty radius
    2. Assign riders to shops
    3. Deliver orders
    Returns: delivered_order_ids, undelivered_order_ids, assignments, idle_rider_ids
    """
    order_regions = build_circular_regions(order_positions, radius)
    shop_regions = build_circular_regions(shop_positions, radius)

    matched_pairs = []
    used_order_ids = set()
    used_shop_ids = set()

    sorted_sr = sorted(shop_regions, key=lambda r: (-len(r["members"]), r["internal_dist"]))

    for sr in sorted_sr:
        if set(sr["members"]).issubset(used_shop_ids):
            continue
        best_or = None
        best_score = -1
        for or_ in order_regions:
            if or_["id"] in used_order_ids:
                continue
            overlap = sum(1 for si in sr["members"] for oi in or_["members"]
                         if euclidean_km(shop_positions[si], order_positions[oi]) <= radius * 3)
            score = overlap * 1000 - or_["internal_dist"]
            if score > best_score:
                best_score = score
                best_or = or_

        if best_or is not None and best_score >= 0:
            matched_pairs.append((sr, best_or))
            used_order_ids.add(best_or["id"])
            for sid in sr["members"]:
                used_shop_ids.add(sid)

    used_sr_ids = {sr["id"] for sr, _ in matched_pairs}
    isolated_shop_regions = [sr for sr in shop_regions if sr["id"] not in used_sr_ids]

    all_shop_assignments = []
    for sr, or_ in matched_pairs:
        all_shop_assignments.append({
            "shops": sr["members"], "orders": or_["members"],
            "cx": sr["cx"], "cy": sr["cy"], "n_orders": len(or_["members"])
        })
    for sr in isolated_shop_regions:
        all_shop_assignments.append({
            "shops": sr["members"], "orders": [],
            "cx": sr["cx"], "cy": sr["cy"], "n_orders": 0
        })

    all_shop_assignments.sort(key=lambda a: -a["n_orders"])

    available_riders = list(range(len(rider_positions)))
    rider_assignments = {}

    for asgn in all_shop_assignments:
        if not available_riders:
            break
        dists = [(euclidean_km((asgn["cx"], asgn["cy"]), rider_positions[r]), r)
                 for r in available_riders]
        dists.sort()
        chosen = dists[0][1]
        available_riders.remove(chosen)
        rider_assignments[chosen] = {
            "shops": asgn["shops"], "orders": asgn["orders"],
            "dist": dists[0][0]
        }

    delivered = []
    for rider_idx, info in rider_assignments.items():
        for oi in info["orders"]:
            delivered.append(oi)

    all_order_ids = list(range(len(order_positions)))
    undelivered = [oi for oi in all_order_ids if oi not in delivered]
    idle_riders = available_riders

    return delivered, undelivered, rider_assignments, idle_riders, order_regions, shop_regions

def assign_riders_to_shops(matched_pairs, isolated_shop_regions, rider_positions,
                           shop_positions, order_positions, radius):
    all_shop_assignments = []
    for sr, or_ in matched_pairs:
        all_shop_assignments.append({
            "shops": sr["members"], "orders": or_["members"],
            "cx": sr["cx"], "cy": sr["cy"], "n_orders": len(or_["members"])
        })
    for sr in isolated_shop_regions:
        all_shop_assignments.append({
            "shops": sr["members"], "orders": [],
            "cx": sr["cx"], "cy": sr["cy"], "n_orders": 0
        })

    all_shop_assignments.sort(key=lambda a: -a["n_orders"])
    available_riders = list(range(len(rider_positions)))
    result = {}

    for asgn in all_shop_assignments:
        if not available_riders:
            break
        dists = [(euclidean_km((asgn["cx"], asgn["cy"]), rider_positions[r]), r)
                 for r in available_riders]
        dists.sort()
        chosen = dists[0][1]
        available_riders.remove(chosen)
        result[chosen] = {"shops": asgn["shops"], "orders": asgn["orders"], "dist": dists[0][0]}

    return result, available_riders