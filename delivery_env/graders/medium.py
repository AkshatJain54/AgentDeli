import math
from typing import List, Dict

def euclidean(a, b) -> float:
   return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

def orders_covered(assignments: list, all_order_ids: List[str]) -> int:
   covered = set()
   for a in assignments:
       for oid in a.get("order_ids", []):
           covered.add(oid)
   return len(covered & set(all_order_ids))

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

def compute_batching_score(assignments: list, n: int) -> float:
   if not assignments:
       return 0.0
   active = [a for a in assignments if a.get("order_ids")]
   if not active:
       return 0.0
   avg_orders = sum(len(a.get("order_ids", [])) for a in active) / len(active)
   max_possible = max(n / max(len(active), 1), 1)
   return min(avg_orders / max(max_possible, 1), 1.0)

def grade_medium(action_dict: dict, env_state: dict) -> float:
   order_coords = {f"order_{i+1}": (o["x"], o["y"]) for i, o in enumerate(env_state.get("orders", []))}
   shop_coords = {f"shop_{i+1}": (s["x"], s["y"]) for i, s in enumerate(env_state.get("shops", []))}
   rider_coords = {f"rider_{chr(65+i)}": (r["x"], r["y"]) for i, r in enumerate(env_state.get("riders", []))}
   n = env_state.get("n_entities", 10)
  
   assignments = action_dict.get("assignments", [])
   all_order_ids = list(order_coords.keys())
  
   coverage = orders_covered(assignments, all_order_ids) / max(n, 1)
   if coverage < 1.0:
       return round(coverage * 0.2, 4)
      
   active_assignments = [a for a in assignments if a.get("order_ids")]
   riders_used = len(active_assignments)
   rider_score = max(0.0, 1.0 - riders_used / max(n, 1))
  
   batching_score = compute_batching_score(assignments, n)
  
   total_dist = compute_route_distance(assignments, order_coords, shop_coords, rider_coords)
   max_dist = n * 15.0
   dist_score = max(0.0, 1.0 - total_dist / max(max_dist, 0.001))
  
   result = 0.35 * coverage + 0.25 * batching_score + 0.25 * dist_score + 0.15 * rider_score
   return round(result, 4)
