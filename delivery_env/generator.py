import math
import random
from typing import List, Tuple

def euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
   return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

def generate_easy_map(n: int = 5, seed: int = None) -> Tuple[List, List, List]:
   """Generate N orders guaranteed >2km apart, with shops nearby and random riders."""
   rng = random.Random(seed)
   orders = []
   attempts = 0
   while len(orders) < n and attempts < 10000:
       candidate = (rng.uniform(0, 10), rng.uniform(0, 10))
       if all(euclidean(candidate, o) > 2.0 for o in orders):
           orders.append(candidate)
       attempts += 1
   while len(orders) < n:
       orders.append((rng.uniform(0, 10), rng.uniform(0, 10)))
      
   shops = [(o[0] + rng.uniform(0.1, 0.4), o[1] + rng.uniform(0.1, 0.4)) for o in orders]
   riders = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(n)]
   return orders, shops, riders

def generate_medium_map(n: int = 10, seed: int = None) -> Tuple[List, List, List]:
   """Generate N orders with 2-3 clear clusters within 0.8km radius."""
   rng = random.Random(seed)
   n_clusters = rng.randint(2, 3)
   cluster_centers = [(rng.uniform(1, 9), rng.uniform(1, 9)) for _ in range(n_clusters)]
  
   orders = []
   for i in range(n):
       center = cluster_centers[i % n_clusters]
       pt = (center[0] + rng.uniform(-0.7, 0.7), center[1] + rng.uniform(-0.7, 0.7))
       pt = (max(0.1, min(9.9, pt[0])), max(0.1, min(9.9, pt[1])))
       orders.append(pt)
      
   shops = []
   for o in orders:
       s = (o[0] + rng.uniform(0.1, 0.5), o[1] + rng.uniform(0.1, 0.5))
       s = (max(0.1, min(9.9, s[0])), max(0.1, min(9.9, s[1])))
       shops.append(s)
      
   riders = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(n)]
   return orders, shops, riders

def generate_hard_map(n: int = 10, seed: int = None) -> Tuple[List, List, List]:
   """Generate N orders with overlapping shop regions (shared shops between two candidate regions)."""
   rng = random.Random(seed)
  
   # Create 2 main clusters that share some nearby shops
   center_a = (2.0 + rng.uniform(-0.3, 0.3), 2.0 + rng.uniform(-0.3, 0.3))
   center_b = (7.0 + rng.uniform(-0.3, 0.3), 7.0 + rng.uniform(-0.3, 0.3))
  
   orders = []
   half = n // 2
   for _ in range(half):
       pt = (center_a[0] + rng.uniform(-0.6, 0.6), center_a[1] + rng.uniform(-0.6, 0.6))
       orders.append((max(0.1, min(9.9, pt[0])), max(0.1, min(9.9, pt[1]))))
   for _ in range(n - half):
       pt = (center_b[0] + rng.uniform(-0.6, 0.6), center_b[1] + rng.uniform(-0.6, 0.6))
       orders.append((max(0.1, min(9.9, pt[0])), max(0.1, min(9.9, pt[1]))))
      
   # Place shops so some are equidistant between clusters (creating overlap)
   shops = []
   for i, o in enumerate(orders):
       if i == half - 1:
           # This shop is near the boundary — creates the conflict
           mid = ((center_a[0] + center_b[0]) / 2 + rng.uniform(-0.3, 0.3),
                  (center_a[1] + center_b[1]) / 2 + rng.uniform(-0.3, 0.3))
           shops.append(mid)
       else:
           s = (o[0] + rng.uniform(0.1, 0.4), o[1] + rng.uniform(0.1, 0.4))
           shops.append((max(0.1, min(9.9, s[0])), max(0.1, min(9.9, s[1]))))
          
   riders = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(n)]
   return orders, shops, riders
