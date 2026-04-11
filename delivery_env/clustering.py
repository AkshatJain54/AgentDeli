import math
from typing import List, Dict, Tuple, Set

def euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
   return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

def find_order_regions(orders: List[Tuple[float, float]], radius: float = 1.0) -> List[List[int]]:
   """
   Find groups of orders within radius km of each other using union-find.
   Returns list of groups (each group = list of order indices).
   """
   n = len(orders)
   parent = list(range(n))
  
   def find(x):
       while parent[x] != x:
           parent[x] = parent[parent[x]]
           x = parent[x]
       return x
      
   def union(x, y):
       parent[find(x)] = find(y)
      
   for i in range(n):
       for j in range(i + 1, n):
           if euclidean(orders[i], orders[j]) <= radius:
               union(i, j)
              
   groups: Dict[int, List[int]] = {}
   for i in range(n):
       root = find(i)
       groups.setdefault(root, []).append(i)
      
   return list(groups.values())

def assign_shops_randomly(n: int, seed: int = None) -> Dict[int, int]:
   """Random bijection: shop_i -> order_j. Each shop assigned to exactly one order."""
   import random
   rng = random.Random(seed)
   order_indices = list(range(n))
   rng.shuffle(order_indices)
   return {shop_idx: order_indices[shop_idx] for shop_idx in range(n)}

def compute_region_distance(indices: List[int], coords: List[Tuple[float, float]]) -> float:
   """Sum of all pairwise distances within a group of indices."""
   total = 0.0
   for i in range(len(indices)):
       for j in range(i + 1, len(indices)):
           total += euclidean(coords[indices[i]], coords[indices[j]])
   return total

def find_shop_regions(
   order_regions: List[List[int]],
   shop_to_order: Dict[int, int]
) -> List[List[int]]:
   """For each order region, find which shops are assigned to orders in it."""
   order_to_shop = {v: k for k, v in shop_to_order.items()}
   shop_regions = []
   for region in order_regions:
       region_shops = [order_to_shop[oi] for oi in region if oi in order_to_shop]
       shop_regions.append(region_shops)
   return shop_regions

def resolve_shop_region_conflicts(
   order_regions: List[List[int]],
   shop_regions: List[List[int]],
   shop_coords: List[Tuple[float, float]]
) -> Tuple[List[List[int]], List[List[int]]]:
   """
   If two shop regions share common shops:
   1. Choose the one that uses fewer riders (one rider can serve shops+orders in same order region)
   2. If tied: choose the one with lower total internal shop distance
   Returns resolved (order_regions, shop_regions).
   """
   n = len(order_regions)
   used = [True] * n
  
   for i in range(n):
       if not used[i]:
           continue
       for j in range(i + 1, n):
           if not used[j]:
               continue
          
           shops_i = set(shop_regions[i])
           shops_j = set(shop_regions[j])
          
           if shops_i & shops_j:  # overlap exists
               # Rider count: fewer shops in same order region = fewer riders needed
               riders_i = 1 if len(set(order_regions[i])) > 0 else len(shop_regions[i])
               riders_j = 1 if len(set(order_regions[j])) > 0 else len(shop_regions[j])
              
               if riders_i < riders_j:
                   used[j] = False
               elif riders_j < riders_i:
                   used[i] = False
                   break
               else:
                   # Tie: lower total internal distance wins
                   dist_i = compute_region_distance(list(shops_i), shop_coords)
                   dist_j = compute_region_distance(list(shops_j), shop_coords)
                   if dist_i <= dist_j:
                       used[j] = False
                   else:
                       used[i] = False
                       break
                      
   final_order_regions = [order_regions[i] for i in range(n) if used[i]]
   final_shop_regions = [shop_regions[i] for i in range(n) if used[i]]
   return final_order_regions, final_shop_regions

def nearest_neighbor_route(
   start: Tuple[float, float],
   waypoints: List[Tuple[float, float]]
) -> List[int]:
   """Return indices of waypoints in nearest-neighbor order from start."""
   if not waypoints:
       return []
   remaining = list(range(len(waypoints)))
   route = []
   current = start
   while remaining:
       nearest = min(remaining, key=lambda i: euclidean(current, waypoints[i]))
       route.append(nearest)
       current = waypoints[nearest]
       remaining.remove(nearest)
   return route

def assign_riders_to_regions(
   order_regions: List[List[int]],
   shop_regions: List[List[int]],
   rider_coords: List[Tuple[float, float]],
   shop_coords: List[Tuple[float, float]]
) -> Dict[int, int]:
   """
   For each region, find the nearest available rider to the shop region centroid.
   Returns {region_idx: rider_idx}.
   """
   available_riders = set(range(len(rider_coords)))
   assignments = {}
  
   for idx, (order_region, shop_region) in enumerate(zip(order_regions, shop_regions)):
       if not shop_region:
           continue
       # Centroid of shop region
       cx = sum(shop_coords[s][0] for s in shop_region) / len(shop_region)
       cy = sum(shop_coords[s][1] for s in shop_region) / len(shop_region)
       centroid = (cx, cy)
      
       if not available_riders:
           # Reuse closest rider if all assigned
           rider_idx = min(range(len(rider_coords)), key=lambda r: euclidean(centroid, rider_coords[r]))
       else:
           rider_idx = min(available_riders, key=lambda r: euclidean(centroid, rider_coords[r]))
           available_riders.discard(rider_idx)
          
       assignments[idx] = rider_idx
      
   return assignments
