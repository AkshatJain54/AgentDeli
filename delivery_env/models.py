from pydantic import BaseModel
from typing import Dict, List, Optional, Any


class Position(BaseModel):
    x: float
    y: float


class OrderEntity(BaseModel):
    id: str
    position: Position
    shop_id: Optional[str] = None  # which shop serves this order


class ShopEntity(BaseModel):
    id: str
    position: Position
    order_ids: List[str] = []  # orders this shop must deliver


class RiderEntity(BaseModel):
    id: str
    position: Position
    available: bool = True


class Region(BaseModel):
    id: str
    center: Position
    radius: float
    member_ids: List[str]  # order or shop ids in this region
    total_internal_distance: float = 0.0


class DeliveryObservation(BaseModel):
    orders: List[OrderEntity]
    shops: List[ShopEntity]
    riders: List[RiderEntity]
    order_regions: List[Region]
    shop_regions: List[Region]
    assignments: Dict[str, Dict[str, Any]]  # rider_id -> {shop_id, order_ids}
    delivered_orders: List[str]
    undelivered_orders: List[str]
    current_drill: int
    current_step: int
    difficulty: str
    absolute_riders: int
    episode_score: float
    accuracy: float


class DeliveryAction(BaseModel):
    assignments: Dict[str, Dict[str, Any]]  # rider_id -> {shop_id: str, order_ids: list}


class StepReward(BaseModel):
    value: float
    breakdown: Dict[str, float]
    episode_score: float
    accuracy: float
    orders_delivered: int
    orders_total: int
    drills_taken: int
    riders_used: int
    riders_saved: int
