import random
import math
from typing import Optional, Dict, List, Tuple

from delivery_env.models import (
   DeliveryObservation, DeliveryAction, DeliveryReward,
   StepResult, Coordinate
)
from delivery_env.generator import generate_easy_map, generate_medium_map, generate_hard_map
from delivery_env.clustering import (
   find_order_regions, assign_shops_randomly, find_shop_regions,
   resolve_shop_region_conflicts, assign_riders_to_regions, euclidean
)
from delivery_env.graders.easy import grade_easy
from delivery_env.graders.medium import grade_medium
from delivery_env.graders.hard import grade_hard

TASK_CONFIG = {
   "easy": {"n": 5, "max_steps": 5, "generator": generate_easy_map},
   "medium": {"n": 10, "max_steps": 8, "generator": generate_medium_map},
   "hard": {"n": 10, "max_steps": 10, "generator": generate_hard_map},
}

class DeliveryEnv:
   def __init__(self):
       self._task_name = "easy"
       self._step = 0
       self._max_steps = 5
       self._done = False
       self._orders: List[Tuple] = []
       self._shops: List[Tuple] = []
       self._riders: List[Tuple] = []
       self._n = 5
       self._last_error: Optional[str] = None

   def reset(self, task_name: str = "easy") -> DeliveryObservation:
       task_name = task_name.lower().strip()
       if task_name not in TASK_CONFIG:
           task_name = "easy"
       config = TASK_CONFIG[task_name]
      
       self._task_name = task_name
       self._n = config["n"]
       self._max_steps = config["max_steps"]
       self._step = 0
       self._done = False
       self._last_error = None
      
       seed = random.randint(0, 99999)
       self._orders, self._shops, self._riders = config["generator"](self._n, seed=seed)
      
       return self._make_observation()

   def step(self, action: DeliveryAction) -> StepResult:
       if self._done:
           obs = self._make_observation()
           return StepResult(observation=obs, reward=0.0, done=True, info={"error": "Episode already done"})
          
       self._step += 1
       self._last_error = None
      
       try:
           action_dict = action.model_dump()
           env_state = self._get_state_dict()
          
           if self._task_name == "easy":
               reward = grade_easy(action_dict, env_state)
           elif self._task_name == "medium":
               reward = grade_medium(action_dict, env_state)
           else:
               reward = grade_hard(action_dict, env_state)
              
           reward = float(max(0.0, min(1.0, reward)))
          
           # Check done conditions
           all_order_ids = {f"order_{i+1}" for i in range(self._n)}
           covered = set()
           for a in action_dict.get("assignments", []):
               covered.update(a.get("order_ids", []))
              
           all_covered = all_order_ids.issubset(covered)
           self._done = all_covered or self._step >= self._max_steps
          
           obs = self._make_observation()
           return StepResult(observation=obs, reward=reward, done=self._done, info={})
          
       except Exception as e:
           self._last_error = str(e)
           obs = self._make_observation()
           return StepResult(observation=obs, reward=0.0, done=False, info={"error": str(e)})

   def state(self) -> dict:
       return self._get_state_dict()

   def _make_observation(self) -> DeliveryObservation:
       return DeliveryObservation(
           step=self._step,
           orders=[Coordinate(x=o[0], y=o[1]) for o in self._orders],
           shops=[Coordinate(x=s[0], y=s[1]) for s in self._shops],
           riders=[Coordinate(x=r[0], y=r[1]) for r in self._riders],
           n_entities=self._n,
           cluster_radius=1.0,
           task_name=self._task_name,
           last_action_error=self._last_error,
       )

   def _get_state_dict(self) -> dict:
       return {
           "step": self._step,
           "task_name": self._task_name,
           "n_entities": self._n,
           "orders": [{"x": o[0], "y": o[1]} for o in self._orders],
           "shops": [{"x": s[0], "y": s[1]} for s in self._shops],
           "riders": [{"x": r[0], "y": r[1]} for r in self._riders],
           "cluster_radius": 1.0,
           "done": self._done,
           "max_steps": self._max_steps,
       }

   def close(self):
       pass
