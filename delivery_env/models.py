"""
Pydantic v2 models for AgentDeli delivery routing environment.
"""
from pydantic import BaseModel
from typing import Dict, List, Optional, Any


class Position(BaseModel):
    x: float  # km from city origin (west edge)
    y: float  # km from city origin (south edge)


class OrderEntity(BaseModel):
    id: str
    position: Position
    shop_id: Optional[str] = None  # which shop serves this order


class ShopEntity(BaseModel):
    id: str
    position: Position
    order_ids: List[str] = []


class RiderEntity(BaseModel):
    id: str
    position: Position
    available: bool = True


class Region(BaseModel):
    id: str
    center: Position
    radius: float
    member_ids: List[str]
    total_internal_distance: float = 0.0
    region_type: str = "order"  # "order" or "shop"


class DeliveryObservation(BaseModel):
    orders: List[OrderEntity]
    shops: List[ShopEntity]
    riders: List[RiderEntity]
    order_regions: List[Region]
    shop_regions: List[Region]
    assignments: Dict[str, Any] = {}
    delivered_orders: List[str] = []
    undelivered_orders: List[str] = []
    current_drill: int = 1
    current_step: int = 0
    difficulty: str = "easy"
    absolute_riders: int = 0
    episode_score: float = 0.0
    accuracy: float = 0.0
    city: str = "Indore"


class DeliveryAction(BaseModel):
    assignments: Dict[str, Any] = {}


class StepReward(BaseModel):
    value: float = 0.0
    breakdown: Dict[str, float] = {}
    episode_score: float = 0.0
    accuracy: float = 0.0
    orders_delivered: int = 0
    orders_total: int = 0
    drills_taken: int = 1
    riders_used: int = 0
    riders_saved: int = 0
