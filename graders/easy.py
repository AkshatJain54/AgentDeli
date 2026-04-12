def grade(episode_data: dict) -> float:
    delivered = episode_data.get("orders_delivered", 0)
    total = max(episode_data.get("orders_total", 1), 1)
    riders_used = episode_data.get("riders_used", 0)
    n_riders = max(episode_data.get("n_riders", 1), 1)
    drills = max(episode_data.get("drills_taken", 1), 1)
    delivery_score = delivered / total
    efficiency = max(0.0, 1.0 - (riders_used / n_riders))
    drill_factor = max(0.0, 1.0 - (drills - 1) * 0.1)
    score = delivery_score * 0.70 + efficiency * 0.20 + drill_factor * 0.10
    return round(min(1.0, max(0.0, score)), 4)
