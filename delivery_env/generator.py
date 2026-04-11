"""
Core algorithms for AgentDeli:
- build_circular_regions: circular clustering of orders/shops
- resolve_region_conflicts: cross-matching with rejection logic
- compute_absolute_riders: minimum riders calculation (always radius=1.0)
- assign_riders_to_shops: dispute-resolution nearest-neighbor assignment
- compute_greedy_action: auto-compute best action for a given env state

NOTE: This module must NOT import from env.py to avoid circular imports.
"""
import math
import random
from typing import Dict, List, Tuple, Any


def euclidean(p1: Tuple, p2: Tuple) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def build_circular_regions(entities: List[Dict], radius: float) -> List[Dict]:
    """
    entities: list of {id, x, y}
    Returns: list of {id, cx, cy, radius, members, internal_dist}

    EXACT ALGORITHM:
    1. Compute neighbor counts for all unassigned entities
    2. Pick unassigned entity with most unassigned neighbors as seed
    3. Collect all unassigned entities within radius OF SEED
    4. Compute centroid of (seed + collected)
    5. Final members = all unassigned entities within radius OF CENTROID
    6. Mark all final members as assigned
    7. Repeat until no unassigned entities remain
    8. Entities with no neighbors still form singleton regions
    """
    if not entities:
        return []

    assigned = set()
    regions = []
    region_counter = 0

    while len(assigned) < len(entities):
        # Find unassigned entity with most unassigned neighbors
        best_seed = None
        best_count = -1

        for e in entities:
            if e["id"] in assigned:
                continue
            count = sum(
                1 for other in entities
                if other["id"] not in assigned
                and other["id"] != e["id"]
                and euclidean((e["x"], e["y"]), (other["x"], other["y"])) <= radius
            )
            if count > best_count:
                best_count = count
                best_seed = e

        if best_seed is None:
            break

        # Collect all unassigned entities within radius OF SEED
        seed_neighbors = [best_seed]
        for e in entities:
            if e["id"] in assigned or e["id"] == best_seed["id"]:
                continue
            if euclidean((best_seed["x"], best_seed["y"]), (e["x"], e["y"])) <= radius:
                seed_neighbors.append(e)

        # Compute centroid of seed + neighbors
        cx = sum(e["x"] for e in seed_neighbors) / len(seed_neighbors)
        cy = sum(e["y"] for e in seed_neighbors) / len(seed_neighbors)

        # Final members = all unassigned entities within radius OF CENTROID
        final_members = []
        for e in entities:
            if e["id"] in assigned:
                continue
            if euclidean((cx, cy), (e["x"], e["y"])) <= radius:
                final_members.append(e)

        if not final_members:
            final_members = [best_seed]

        # Recompute centroid of final members (true center)
        cx = sum(e["x"] for e in final_members) / len(final_members)
        cy = sum(e["y"] for e in final_members) / len(final_members)

        # Compute internal distance (sum of all pairwise distances)
        internal_dist = 0.0
        for i, a in enumerate(final_members):
            for b in final_members[i + 1:]:
                internal_dist += euclidean((a["x"], a["y"]), (b["x"], b["y"]))

        region_id = f"region_{region_counter}"
        region_counter += 1

        for e in final_members:
            assigned.add(e["id"])

        regions.append({
            "id": region_id,
            "cx": cx,
            "cy": cy,
            "radius": radius,
            "members": [e["id"] for e in final_members],
            "internal_dist": internal_dist,
        })

    return regions


def resolve_region_conflicts(
    order_regions: List[Dict],
    shop_regions: List[Dict],
    orders: List[Dict],
    shops: List[Dict],
) -> Tuple[List[Tuple[str, str]], List[Dict], List[str], List[str]]:
    """
    Cross-match shop regions to order regions.

    Returns:
        matched_pairs       – list of (shop_region_id, order_region_id)
        final_shop_regions  – winning shop regions (not rejected)
        rejected_shop_ids   – list of rejected shop_region ids
        rejected_order_ids  – list of rejected order_region ids

    Rules (applied in order):
    1. Geographic overlap: sr_center within (sr_radius + or_radius)*1.5 of or_center
    2. For each order region, rank competing shop regions:
       a. More shops in region wins
       b. Tie → less internal distance wins
       c. Tie → shops physically inside the order region wins (same-zone bonus)
    3. Losers are rejected; if a shop region has shops inside an order region AND
       another shop region covers the same order region with a subset of those shops,
       the redundant shop region is rejected.
    4. Order regions with no winning shop region are left unmatched (isolated).
    """
    shop_pos: Dict[str, Tuple[float, float]] = {s["id"]: (s["x"], s["y"]) for s in shops}

    rejected_shop_region_ids: set = set()
    rejected_order_region_ids: set = set()
    matched_pairs: List[Tuple[str, str]] = []

    # Build candidates: for each order_region, find overlapping shop_regions
    order_region_candidates: Dict[str, List[Dict]] = {}
    for or_ in order_regions:
        candidates = []
        for sr in shop_regions:
            dist = euclidean((or_["cx"], or_["cy"]), (sr["cx"], sr["cy"]))
            if dist <= (or_["radius"] + sr["radius"]) * 1.5:
                candidates.append(sr)
        order_region_candidates[or_["id"]] = candidates

    shop_region_claimed: Dict[str, str] = {}  # sr_id -> or_id

    def sr_sort_key(sr: Dict, or_: Dict) -> Tuple:
        """Lower = higher priority."""
        n_shops = len(sr["members"])
        internal = sr["internal_dist"]
        # Count shops physically inside the order region (same-zone bonus)
        shops_inside = sum(
            1 for sid in sr["members"]
            if sid in shop_pos
            and euclidean(shop_pos[sid], (or_["cx"], or_["cy"])) <= or_["radius"]
        )
        return (-n_shops, internal, -shops_inside)

    for or_ in order_regions:
        if or_["id"] in rejected_order_region_ids:
            continue

        active_candidates = [
            c for c in order_region_candidates.get(or_["id"], [])
            if c["id"] not in rejected_shop_region_ids
        ]
        if not active_candidates:
            continue

        if len(active_candidates) == 1:
            winner = active_candidates[0]
        else:
            active_candidates.sort(key=lambda sr: sr_sort_key(sr, or_))
            winner = active_candidates[0]
            # Reject losers
            for loser in active_candidates[1:]:
                rejected_shop_region_ids.add(loser["id"])

        # Check if winner is already claimed by a different order region
        if winner["id"] in shop_region_claimed:
            # Already matched → this order region gets no match
            rejected_order_region_ids.add(or_["id"])
        else:
            matched_pairs.append((winner["id"], or_["id"]))
            shop_region_claimed[winner["id"]] = or_["id"]

    final_shop_regions = [
        sr for sr in shop_regions if sr["id"] not in rejected_shop_region_ids
    ]
    return (
        matched_pairs,
        final_shop_regions,
        list(rejected_shop_region_ids),
        list(rejected_order_region_ids),
    )


def compute_absolute_riders(
    orders_pos: List[Tuple[float, float]],
    shops_pos: List[Tuple[float, float]],
    radius: float = 1.0,
) -> int:
    """
    Compute minimum riders needed using fixed radius=1.0 km.
    This is ALWAYS called with radius=1.0 regardless of difficulty.
    """
    if not orders_pos and not shops_pos:
        return 0
    if not orders_pos:
        return len(shops_pos)
    if not shops_pos:
        return len(orders_pos)

    orders = [{"id": f"o{i}", "x": p[0], "y": p[1]} for i, p in enumerate(orders_pos)]
    shops = [{"id": f"s{i}", "x": p[0], "y": p[1]} for i, p in enumerate(shops_pos)]

    order_regions = build_circular_regions(orders, radius)
    shop_regions = build_circular_regions(shops, radius)

    matched_pairs, final_shop_regions, _, _ = resolve_region_conflicts(
        order_regions, shop_regions, orders, shops
    )

    # Shops accounted for in matched pairs
    matched_shop_ids: set = set()
    for sr_id, _ in matched_pairs:
        for sr in final_shop_regions:
            if sr["id"] == sr_id:
                matched_shop_ids.update(sr["members"])

    n_pairs = len(matched_pairs)

    # Isolated shops (not part of any matched shop region)
    all_shop_ids = {s["id"] for s in shops}
    n_isolated = len(all_shop_ids - matched_shop_ids)

    return max(1, n_pairs + n_isolated)


def assign_riders_to_shops(
    shops_data: List[Dict],
    riders_data: List[Dict],
    shop_order_map: Dict[str, List[str]],
) -> Dict[str, Dict[str, Any]]:
    """
    Dispute-resolution nearest-neighbor rider assignment.

    shops_data: list of {id, x, y, order_ids}
    riders_data: list of {id, x, y, available}
    shop_order_map: {shop_id: [order_ids]}

    Returns: {rider_id: {shop_id: str, order_ids: list}}

    Algorithm:
    1. Sort shops by number of assigned orders descending (more orders = higher priority)
    2. Each shop greedily claims nearest available rider
    3. Conflicts: shop with MORE orders wins; tie → shorter total delivery distance wins
    4. Loser iterates to next nearest available rider
    """
    available: Dict[str, Dict] = {
        r["id"]: r for r in riders_data if r.get("available", True)
    }
    assignments: Dict[str, Dict[str, Any]] = {}  # rider_id -> {shop_id, order_ids}

    # Sort shops by number of orders descending
    sorted_shops = sorted(
        shops_data,
        key=lambda s: -len(s.get("order_ids", shop_order_map.get(s["id"], [])))
    )

    # For each shop, ranked rider list (nearest first)
    def ranked_riders(shop: Dict) -> List[str]:
        sp = (shop["x"], shop["y"])
        return sorted(
            available.keys(),
            key=lambda rid: euclidean(sp, (available[rid]["x"], available[rid]["y"]))
        )

    # tentative_claims: rider_id -> shop_id that claimed it
    tentative: Dict[str, str] = {}  # rider_id -> shop_id
    shop_to_rider: Dict[str, str] = {}  # shop_id -> rider_id
    shop_rank_ptr: Dict[str, int] = {s["id"]: 0 for s in sorted_shops}
    shop_rider_rank: Dict[str, List[str]] = {}

    # Precompute ranked rider lists per shop
    for s in sorted_shops:
        shop_rider_rank[s["id"]] = sorted(
            available.keys(),
            key=lambda rid: euclidean(
                (s["x"], s["y"]),
                (available[rid]["x"], available[rid]["y"])
            )
        )

    # Deferred-acceptance style: shops propose in priority order
    unmatched = list(sorted_shops)
    max_iter = len(sorted_shops) * (len(available) + 1) + 1

    for _ in range(max_iter):
        if not unmatched:
            break
        shop = unmatched.pop(0)
        sid = shop["id"]
        ranked = shop_rider_rank.get(sid, [])
        ptr = shop_rank_ptr.get(sid, 0)

        if ptr >= len(ranked):
            continue  # No more riders for this shop

        chosen_rider = ranked[ptr]
        shop_rank_ptr[sid] = ptr + 1

        if chosen_rider not in tentative:
            # Rider is free — claim it
            tentative[chosen_rider] = sid
            shop_to_rider[sid] = chosen_rider
        else:
            # Conflict — compare with current holder
            current_holder_id = tentative[chosen_rider]
            current_holder = next(
                (s for s in sorted_shops if s["id"] == current_holder_id), None
            )

            def n_orders(s: Dict) -> int:
                return len(s.get("order_ids", shop_order_map.get(s["id"], [])))

            def total_dist(s: Dict) -> float:
                sp = (s["x"], s["y"])
                return sum(
                    euclidean(sp, (available[r]["x"], available[r]["y"]))
                    for r in [chosen_rider]
                )

            shop_orders = n_orders(shop)
            holder_orders = n_orders(current_holder) if current_holder else 0

            if shop_orders > holder_orders or (
                shop_orders == holder_orders
                and current_holder is not None
                and total_dist(shop) <= total_dist(current_holder)
            ):
                # New shop wins – displace holder
                tentative[chosen_rider] = sid
                shop_to_rider[sid] = chosen_rider
                # Remove holder's claim
                if current_holder_id in shop_to_rider:
                    del shop_to_rider[current_holder_id]
                if current_holder:
                    unmatched.insert(0, current_holder)  # holder goes back in queue
            else:
                # Current holder keeps rider; this shop tries next rider
                unmatched.insert(0, shop)  # retry with next pointer

    # Build final assignments dict
    for rider_id, sid in tentative.items():
        shop_obj = next((s for s in sorted_shops if s["id"] == sid), None)
        if shop_obj:
            order_ids = shop_obj.get("order_ids", shop_order_map.get(sid, []))
            assignments[rider_id] = {"shop_id": sid, "order_ids": order_ids}

    return assignments


def compute_greedy_action(env_state: dict) -> Dict[str, Dict[str, Any]]:
    """
    Compute the best greedy action for a given env state dict.
    Returns assignments in DeliveryAction format: {rider_id: {shop_id, order_ids}}.
    """
    shops = env_state.get("shops", [])
    riders = env_state.get("riders", [])

    shops_data = [
        {
            "id": s.id,
            "x": s.position.x,
            "y": s.position.y,
            "order_ids": s.order_ids,
        }
        for s in shops
    ]
    riders_data = [
        {
            "id": r.id,
            "x": r.position.x,
            "y": r.position.y,
            "available": r.available,
        }
        for r in riders
    ]
    shop_order_map = {s.id: s.order_ids for s in shops}

    return assign_riders_to_shops(shops_data, riders_data, shop_order_map)
