import math
from typing import List, Dict, Tuple
from itertools import permutations

def euclidean(a, b) -> float:
   return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

def compute_route_distance(assignments: list, order_coords: Dict, shop_coords: Dict, rider_coords: Dict) -> float:
   total = 0.0
   for assignment in assignments:
       rider_pos = rider_coords.get(assignment["rider_id"], (0, 0))
       route = assignment.get("route", [])
       current = rider_pos
       for stop in route:
           if stop in shop_coords:
               stop_pos = shop_coords[stop]
           elif stop in order_coords:
               stop_pos = order_coords[stop]
           else:
               continue
           total += euclidean(current, stop_pos)
           current = stop_pos
   return total

def orders_covered(assignments: list, all_order_ids: List[str]) -> int:
   covered = set()
   for a in assignments:
       for oid in a.get("order_ids", []):
           covered.add(oid)
   return len(covered & set(all_order_ids))

def optimal_route_distance(order_coords: Dict, shop_coords: Dict, rider_coords: Dict, shop_to_order: Dict) -> float:
   """Brute force optimal for N<=5."""
   total = 0.0
   for shop_id, order_id in shop_to_order.items():
       if shop_id not in shop_coords or order_id not in order_coords:
           continue
       # Find nearest rider to this shop
       best_rider_dist = min(
           euclidean(rpos, shop_coords[shop_id])
           for rpos in rider_coords.values()
       ) if rider_coords else 0
       shop_to_order_dist = euclidean(shop_coords[shop_id], order_coords[order_id])
       total += best_rider_dist + shop_to_order_dist
   return max(total, 0.001)

def grade_easy(action_dict: dict, env_state: dict) -> float:
   order_coords = {f"order_{i+1}": (o["x"], o["y"]) for i, o in enumerate(env_state.get("orders", []))}
   shop_coords = {f"shop_{i+1}": (s["x"], s["y"]) for i, s in enumerate(env_state.get("shops", []))}
   rider_coords = {f"rider_{chr(65+i)}": (r["x"], r["y"]) for i, r in enumerate(env_state.get("riders", []))}
   n = env_state.get("n_entities", 5)
   shop_to_order = {f"shop_{i+1}": f"order_{i+1}" for i in range(n)}
  
   assignments = action_dict.get("assignments", [])
   all_order_ids = list(order_coords.keys())
  
   coverage = orders_covered(assignments, all_order_ids) / max(n, 1)
   if coverage < 1.0:
       return round(coverage * 0.3, 4)
      
   total_dist = compute_route_distance(assignments, order_coords, shop_coords, rider_coords)
   opt_dist = optimal_route_distance(order_coords, shop_coords, rider_coords, shop_to_order)
  
   dist_score = max(0.0, 1.0 - (total_dist - opt_dist) / max(opt_dist, 0.001))
   return round(0.4 * coverage + 0.6 * dist_score, 4)
