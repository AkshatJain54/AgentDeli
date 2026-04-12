def grade(episode_data: dict) -> float:
    delivered = episode_data.get("orders_delivered", 0)
    total = max(episode_data.get("orders_total", 1), 1)
    drills = max(episode_data.get("drills_taken", 1), 1)
    delivery_score = delivered / total
    completion_bonus = 0.40 if delivered >= total else 0.0
    drill_factor = max(0.0, 1.0 - (drills - 1) * 0.10)
    score = delivery_score * 0.50 + completion_bonus + drill_factor * 0.10
    return round(min(1.0, max(0.0, score)), 4)
