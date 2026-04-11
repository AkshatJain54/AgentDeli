import math
from typing import List, Dict
from delivery_env.graders.medium import grade_medium

def euclidean(a, b) -> float:
   return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

def resolve_conflict_check(action_dict: dict, env_state: dict) -> float:
   """
   Check if agent correctly resolved the shop region conflict.
   Returns 1.0 if optimal, 0.6 if valid but suboptimal, 0.0 if unresolved.
   """
   assignments = action_dict.get("assignments", [])
   n = env_state.get("n_entities", 10)
   if not assignments:
       return 0.0
      
   # Check for duplicate order assignments (conflict unresolved)
   all_assigned_orders = []
   for a in assignments:
       all_assigned_orders.extend(a.get("order_ids", []))
   if len(all_assigned_orders) != len(set(all_assigned_orders)):
       return 0.0  # Duplicate orders = conflict not resolved
      
   # Check if batching is happening (indicator of optimal region selection)
   active = [a for a in assignments if len(a.get("order_ids", [])) > 1]
   if len(active) >= 2:
       return 1.0  # Multiple riders batching = optimal
   elif len(active) >= 1:
       return 0.6  # Some batching = valid but suboptimal
   else:
       return 0.3  # No batching

def grade_hard(action_dict: dict, env_state: dict) -> float:
   base_score = grade_medium(action_dict, env_state)
   conflict_score = resolve_conflict_check(action_dict, env_state)
  
   assignments = action_dict.get("assignments", [])
   n = env_state.get("n_entities", 10)
   active = [a for a in assignments if a.get("order_ids")]
   riders_used = len(active)
   rider_bonus = max(0.0, 1.0 - riders_used / max(n, 1))
  
   result = 0.45 * base_score + 0.35 * conflict_score + 0.20 * rider_bonus
   return round(result, 4)
