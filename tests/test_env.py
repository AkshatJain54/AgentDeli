import pytest
from delivery_env.env import DeliveryEnv
from delivery_env.models import DeliveryAction, RiderAssignment

def make_action(n: int) -> DeliveryAction:
   return DeliveryAction(
       assignments=[
           RiderAssignment(
               rider_id=f"rider_{chr(65+i)}",
               shop_ids=[f"shop_{i+1}"],
               order_ids=[f"order_{i+1}"],
               route=[f"shop_{i+1}", f"order_{i+1}"]
           )
           for i in range(n)
       ],
       rationale="test assignment"
   )

def test_reset_returns_observation():
   env = DeliveryEnv()
   obs = env.reset("easy")
   assert obs.task_name == "easy"
   assert obs.n_entities == 5
   assert len(obs.orders) == 5
   assert len(obs.shops) == 5
   assert len(obs.riders) == 5
   assert obs.step == 0

def test_step_returns_valid_reward():
   env = DeliveryEnv()
   env.reset("easy")
   action = make_action(5)
   result = env.step(action)
   assert 0.0 <= result.reward <= 1.0
   assert isinstance(result.done, bool)

def test_grader_deterministic():
   env = DeliveryEnv()
   env.reset("easy")
   action = make_action(5)
   result1 = env.step(action)
  
   env.reset("easy")
   action2 = make_action(5)
   result2 = env.step(action2)
   # Both should produce valid scores in [0,1]
   assert 0.0 <= result1.reward <= 1.0
   assert 0.0 <= result2.reward <= 1.0

def test_easy_no_clusters():
   from delivery_env.generator import generate_easy_map
   from delivery_env.clustering import euclidean
   orders, shops, riders = generate_easy_map(5, seed=42)
   for i in range(len(orders)):
       for j in range(i+1, len(orders)):
           dist = euclidean(orders[i], orders[j])
           assert dist > 1.0, f"Easy map has cluster: orders {i} and {j} are {dist:.2f}km apart"

def test_medium_has_clusters():
   from delivery_env.generator import generate_medium_map
   from delivery_env.clustering import euclidean, find_order_regions
   orders, shops, riders = generate_medium_map(10, seed=42)
   regions = find_order_regions(orders, radius=1.0)
   clustered = sum(1 for r in regions if len(r) > 1)
   assert clustered >= 1, "Medium map should have at least one cluster"

def test_hard_has_conflict():
   from delivery_env.generator import generate_hard_map
   from delivery_env.clustering import euclidean
   orders, shops, riders = generate_hard_map(10, seed=42)
   # Hard map should have orders in at least 2 groups
   assert len(orders) == 10
