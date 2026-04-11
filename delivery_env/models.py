from pydantic import BaseModel
from typing import List, Optional

class Coordinate(BaseModel):
   x: float
   y: float

class DeliveryObservation(BaseModel):
   step: int
   orders: List[Coordinate]
   shops: List[Coordinate]
   riders: List[Coordinate]
   n_entities: int
   cluster_radius: float = 1.0
   task_name: str
   last_action_error: Optional[str] = None

class RiderAssignment(BaseModel):
   rider_id: str
   shop_ids: List[str]
   order_ids: List[str]
   route: List[str]

class DeliveryAction(BaseModel):
   assignments: List[RiderAssignment]
   rationale: str = ""

class DeliveryReward(BaseModel):
   step_reward: float
   total_distance: float
   orders_covered: int
   riders_used: int
   conflict_penalties: int
   efficiency_bonus: float

class StepResult(BaseModel):
   observation: DeliveryObservation
   reward: float
   done: bool
   info: dict
