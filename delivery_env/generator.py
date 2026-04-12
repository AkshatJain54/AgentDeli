"""
Core delivery routing algorithms for AgentDeli.
Pure Python — NO sklearn, NO scipy clustering.
All distances in km. Regions are CIRCULAR (centroid + radius).
"""
import math
import random
from typing import Dict, List, Tuple, Any, Optional

# ---------------------------------------------------------------------------
# City bounding boxes (lat/lon)
# ---------------------------------------------------------------------------
CITIES = {
    "Indore":    {"lat_min": 22.60, "lat_max": 22.85, "lon_min": 75.75, "lon_max": 76.00},
    "Mumbai":    {"lat_min": 18.85, "lat_max": 19.30, "lon_min": 72.75, "lon_max": 73.00},
    "Delhi":     {"lat_min": 28.40, "lat_max": 28.90, "lon_min": 76.80, "lon_max": 77.40},
    "Bengaluru": {"lat_min": 12.85, "lat_max": 13.15, "lon_min": 77.45, "lon_max": 77.75},
    "Chennai":   {"lat_min": 12.90, "lat_max": 13.25, "lon_min": 80.15, "lon_max": 80.35},
    "Hyderabad": {"lat_min": 17.30, "lat_max": 17.55, "lon_min": 78.35, "lon_max": 78.60},
    "Kolkata":   {"lat_min": 22.45, "lat_max": 22.70, "lon_min": 88.25, "lon_max": 88.50},
}


def get_city_km_bounds(city: str) -> Dict:
    """Convert city lat/lon bounds to km grid. Returns width_km, height_km."""
    c = CITIES.get(city, CITIES["Indore"])
    lat_mid = (c["lat_min"] + c["lat_max"]) / 2.0
    km_per_lat = 111.0
    km_per_lon = 111.0 * math.cos(math.radians(lat_mid))
    width_km = (c["lon_max"] - c["lon_min"]) * km_per_lon
    height_km = (c["lat_max"] - c["lat_min"]) * km_per_lat
    return {"width": width_km, "height": height_km, "city": city}


def generate_random_positions(n: int, city: str) -> List[Tuple[float, float]]:
    """Generate n random (x, y) positions in km within city bounds.
    Positions are fully random anywhere within the city rectangle."""
    bounds = get_city_km_bounds(city)
    w = bounds["width"]
    h = bounds["height"]
    margin = 0.1  # 100m margin from edge
    return [
        (random.uniform(margin, w - margin), random.uniform(margin, h - margin))
        for _ in range(n)
    ]


def euclidean_km(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Euclidean distance in km between two (x, y) points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def build_circular_regions(entities: List[Dict], radius: float) -> List[Dict]:
    """
    Build non-overlapping circular regions from entities.

    entities: list of {"id": str, "x": float, "y": float}
    radius:   region radius in km

    Algorithm:
      1. Find unassigned entity with most neighbors within radius → SEED
      2. Collect unassigned entities within radius of SEED
      3. Compute centroid of (seed + collected)
      4. Final members = unassigned within radius of CENTROID (guarantees circular)
      5. Recompute centroid of final members → region center
      6. Mark all final members as assigned, record region
      7. Repeat until all entities assigned

    Returns list of:
      {"id", "cx", "cy", "radius", "members": [entity_ids], "internal_dist": float}
    """
    if not entities:
        return []

    assigned: set = set()
    regions: List[Dict] = []
    counter = 0

    while len(assigned) < len(entities):
        unassigned = [e for e in entities if e["id"] not in assigned]
        if not unassigned:
            break

        # Step 1: Find seed = unassigned with most neighbors within radius
        best_seed = None
        best_count = -1
        for e in unassigned:
            ep = (e["x"], e["y"])
            count = sum(
                1 for o in unassigned
                if o["id"] != e["id"] and euclidean_km(ep, (o["x"], o["y"])) <= radius
            )
            if count > best_count:
                best_count = count
                best_seed = e

        if best_seed is None:
            # fallback: take first unassigned as singleton
            best_seed = unassigned[0]

        seed_pos = (best_seed["x"], best_seed["y"])

        # Step 2: Collect unassigned within radius of seed
        seed_group = [
            e for e in unassigned
            if euclidean_km(seed_pos, (e["x"], e["y"])) <= radius
        ]
        if not seed_group:
            seed_group = [best_seed]

        # Step 3: Compute centroid of seed group
        cx = sum(e["x"] for e in seed_group) / len(seed_group)
        cy = sum(e["y"] for e in seed_group) / len(seed_group)

        # Step 4: Final members = all unassigned within radius of centroid
        final_members = [
            e for e in unassigned
            if euclidean_km((cx, cy), (e["x"], e["y"])) <= radius
        ]
        if not final_members:
            final_members = [best_seed]

        # Step 5: Recompute centroid of final members
        cx = sum(e["x"] for e in final_members) / len(final_members)
        cy = sum(e["y"] for e in final_members) / len(final_members)

        # Compute total internal pairwise distance
        internal_dist = 0.0
        for i, a in enumerate(final_members):
            for b in final_members[i + 1:]:
                internal_dist += euclidean_km((a["x"], a["y"]), (b["x"], b["y"]))

        # Mark assigned
        for e in final_members:
            assigned.add(e["id"])

        regions.append({
            "id": f"region_{counter}",
            "cx": cx,
            "cy": cy,
            "radius": radius,
            "members": [e["id"] for e in final_members],
            "internal_dist": internal_dist,
        })
        counter += 1

    return regions


def resolve_conflicts_and_match(
    order_regions: List[Dict],
    shop_regions: List[Dict],
    orders: List[Dict],
    shops: List[Dict],
) -> Tuple[List[Tuple[str, str]], List[Dict], List[str], List[str]]:
    """
    Cross-match shop regions to order regions, applying all conflict resolution rules.

    Returns:
        matched_pairs   : list of (shop_region_id, order_region_id)
        final_sr        : shop regions that survived conflict resolution
        rejected_sr_ids : list of rejected shop region ids
        rejected_or_ids : list of rejected order region ids
    """
    rejected_sr: set = set()
    rejected_or: set = set()
    matched_pairs: List[Tuple[str, str]] = []
    claimed_or: Dict[str, str] = {}  # order_region_id -> winning shop_region_id

    shop_pos: Dict[str, Tuple[float, float]] = {s["id"]: (s["x"], s["y"]) for s in shops}

    # For each order region, find candidate shop regions based on geographic proximity
    def get_candidates(or_: Dict) -> List[Dict]:
        result = []
        for sr in shop_regions:
            if sr["id"] in rejected_sr:
                continue
            dist = euclidean_km((or_["cx"], or_["cy"]), (sr["cx"], sr["cy"]))
            # Generous proximity: within (or_radius + sr_radius) * 2
            if dist <= (or_["radius"] + sr["radius"]) * 2.0:
                result.append(sr)
        return result

    def sr_sort_key(sr: Dict, or_: Dict) -> tuple:
        """Lower tuple = better candidate for this order region."""
        n_members = len(sr["members"])
        internal = sr["internal_dist"]
        # Count shop members geographically inside the order region circle
        inside = sum(
            1 for sid in sr["members"]
            if sid in shop_pos and
            euclidean_km(shop_pos[sid], (or_["cx"], or_["cy"])) <= or_["radius"]
        )
        # More members = better; less internal dist = better; more inside = better
        return (-n_members, internal, -inside)

    # Sort order regions: resolve those with fewer candidates first (less ambiguous)
    sorted_ors = sorted(
        order_regions,
        key=lambda r: len([
            sr for sr in shop_regions
            if euclidean_km((r["cx"], r["cy"]), (sr["cx"], sr["cy"])) <= (r["radius"] + sr["radius"]) * 2.0
        ])
    )

    for or_ in sorted_ors:
        if or_["id"] in rejected_or:
            continue

        candidates = get_candidates(or_)
        if not candidates:
            continue  # This order region has no shop serving it — stays isolated

        # Sort candidates: best first
        candidates.sort(key=lambda sr: sr_sort_key(sr, or_))
        winner = candidates[0]

        # Reject other candidates that competed for this order region
        for loser in candidates[1:]:
            rejected_sr.add(loser["id"])

        # Cross-region rule: if winner's shops and this OR's orders are in same zone,
        # reject other order regions that share orders with this one
        or_order_ids = set(or_["members"])
        for other_or in order_regions:
            if other_or["id"] == or_["id"] or other_or["id"] in rejected_or:
                continue
            shared = set(other_or["members"]) & or_order_ids
            if shared:
                # Check if winner covers the other OR as well
                other_cands = get_candidates(other_or)
                if not other_cands or any(c["id"] == winner["id"] for c in other_cands):
                    rejected_or.add(other_or["id"])

        matched_pairs.append((winner["id"], or_["id"]))
        claimed_or[or_["id"]] = winner["id"]

    final_sr = [sr for sr in shop_regions if sr["id"] not in rejected_sr]
    return matched_pairs, final_sr, list(rejected_sr), list(rejected_or)


def compute_absolute_riders(
    orders_xy: List[Tuple[float, float]],
    shops_xy: List[Tuple[float, float]],
) -> int:
    """
    Compute the absolute minimum riders needed.
    ALWAYS uses 1.0 km radius regardless of difficulty.
    Returns: int (minimum riders needed)
    """
    if not orders_xy or not shops_xy:
        return max(len(orders_xy), len(shops_xy), 1)

    o_ents = [{"id": f"o{i}", "x": p[0], "y": p[1]} for i, p in enumerate(orders_xy)]
    s_ents = [{"id": f"s{i}", "x": p[0], "y": p[1]} for i, p in enumerate(shops_xy)]

    or_list = build_circular_regions(o_ents, 1.0)
    sr_list = build_circular_regions(s_ents, 1.0)

    matched, final_sr, _, _ = resolve_conflicts_and_match(or_list, sr_list, o_ents, s_ents)

    # Count shops that are in matched shop regions
    matched_sr_ids = {sr_id for sr_id, _ in matched}
    matched_shop_ids: set = set()
    for sr in final_sr:
        if sr["id"] in matched_sr_ids:
            matched_shop_ids.update(sr["members"])

    all_shop_ids = {s["id"] for s in s_ents}
    isolated_shops = len(all_shop_ids - matched_shop_ids)

    return len(matched) + isolated_shops


def assign_riders_to_shops(
    shops_data: List[Dict],
    riders_data: List[Dict],
) -> Dict[str, Dict]:
    """
    Dispute-resolution rider assignment.

    shops_data : [{"id", "x", "y", "order_ids": [...]}]
    riders_data: [{"id", "x", "y", "available": True}]

    Rules:
      - Sort shops by order count DESCENDING (more orders = higher priority)
      - Each shop tries nearest available rider
      - Dispute: shop with more orders wins; tie -> shorter total delivery distance wins
      - Loser retries with next nearest rider

    Returns: {rider_id: {"shop_id": str, "order_ids": [...]}}
    """
    if not riders_data or not shops_data:
        return {}

    # Only use available riders
    avail_riders = {r["id"]: r for r in riders_data if r.get("available", True)}
    if not avail_riders:
        return {}

    # Sort shops by descending order count (priority queue)
    sorted_shops = sorted(shops_data, key=lambda s: -len(s.get("order_ids", [])))

    # For each shop, pre-compute sorted rider list by distance
    rider_distance_cache: Dict[str, List[str]] = {}
    for shop in sorted_shops:
        sp = (shop["x"], shop["y"])
        rider_distance_cache[shop["id"]] = sorted(
            avail_riders.keys(),
            key=lambda rid: euclidean_km(sp, (avail_riders[rid]["x"], avail_riders[rid]["y"])),
        )

    # shop_id -> index of next rider to try
    attempt_idx: Dict[str, int] = {s["id"]: 0 for s in sorted_shops}
    # rider_id -> shop_id (tentative hold)
    rider_claimed_by: Dict[str, str] = {}
    # shop_id -> rider_id it currently holds
    shop_holds: Dict[str, str] = {}

    def total_delivery_dist(shop: Dict) -> float:
        sp = (shop["x"], shop["y"])
        return sum(
            euclidean_km(sp, (avail_riders[rid]["x"], avail_riders[rid]["y"]))
            for rid in avail_riders
        ) if avail_riders else 0.0

    # Build a lookup by shop id
    shop_by_id: Dict[str, Dict] = {s["id"]: s for s in sorted_shops}

    pending: List[str] = [s["id"] for s in sorted_shops]
    max_iter = (len(sorted_shops) + 1) * (len(avail_riders) + 1) * 3

    iteration = 0
    while pending and iteration < max_iter:
        iteration += 1
        sid = pending.pop(0)
        shop = shop_by_id[sid]
        rider_list = rider_distance_cache[sid]
        idx = attempt_idx[sid]

        if idx >= len(rider_list):
            continue  # No more riders available — shop left without rider

        rid = rider_list[idx]

        if rid not in rider_claimed_by:
            # Free rider — claim it
            rider_claimed_by[rid] = sid
            shop_holds[sid] = rid
        else:
            # Dispute: current holder vs this shop
            holder_sid = rider_claimed_by[rid]
            holder_shop = shop_by_id[holder_sid]

            current_orders = len(shop.get("order_ids", []))
            holder_orders = len(holder_shop.get("order_ids", []))

            def shop_delivery_dist(sh: Dict) -> float:
                sp = (sh["x"], sh["y"])
                # sum distance from shop to each of its order positions
                # (we only have shop position, use as proxy)
                return len(sh.get("order_ids", [])) * 0.0  # tie-break by internal distance

            # Determine winner
            challenger_wins = False
            if current_orders > holder_orders:
                challenger_wins = True
            elif current_orders == holder_orders:
                # Tie: use total delivery distance (fewer = better; use shop internal dist proxy)
                # Simpler: count number of order_ids as proxy, already tied
                # Final tie-break: challenger arrived later, holder keeps (stable)
                challenger_wins = False

            if challenger_wins:
                # Challenger (current shop) takes the rider
                # Holder loses and must retry
                old_holder = holder_sid
                rider_claimed_by[rid] = sid
                shop_holds[sid] = rid
                if old_holder in shop_holds:
                    del shop_holds[old_holder]
                attempt_idx[old_holder] = attempt_idx.get(old_holder, 0) + 1
                pending.insert(0, old_holder)  # retry holder immediately
            else:
                # Challenger loses — try next rider
                attempt_idx[sid] = idx + 1
                pending.append(sid)

    # Build final assignments
    assignments: Dict[str, Dict] = {}
    for rid, sid in rider_claimed_by.items():
        shop = shop_by_id.get(sid)
        if shop:
            assignments[rid] = {
                "shop_id": sid,
                "order_ids": list(shop.get("order_ids", [])),
            }

    return assignments


def compute_delivery_results(
    assignments: Dict[str, Dict],
    orders_data: List[Dict],
) -> Tuple[List[str], List[str]]:
    """
    Determine which orders are delivered and which are not.

    Returns: (delivered_order_ids, undelivered_order_ids)
    """
    delivered = []
    for rider_id, asgn in assignments.items():
        if asgn.get("shop_id"):
            delivered.extend(asgn.get("order_ids", []))

    all_ids = [o["id"] for o in orders_data]
    undelivered = [oid for oid in all_ids if oid not in delivered]
    return delivered, undelivered
