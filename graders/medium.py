def grade(episode_data: dict) -> float:
    delivered = episode_data.get("orders_delivered", 0)
    total = max(episode_data.get("orders_total", 1), 1)
    drills = max(episode_data.get("drills_taken", 1), 1)
    delivery_score = delivered / total
    drill_factor = max(0.0, 1.0 - (drills - 1) * 0.15)
    score = delivery_score * 0.80 + drill_factor * 0.20
    return round(min(1.0, max(0.0, score)), 4)
