def grade(episode_data: dict) -> float:
    delivered = episode_data.get("orders_delivered", 0)
    total = max(episode_data.get("orders_total", 1), 1)
    drills = max(episode_data.get("drills_taken", 1), 1)
    abs_riders = max(episode_data.get("absolute_riders", 1), 1)
    n_riders = max(episode_data.get("n_riders", 1), 1)
    delivery_score = delivered / total
    scarcity_bonus = max(0.0, 1.0 - n_riders / abs_riders) * 0.30
    drill_factor = max(0.0, 1.0 - (drills - 1) * 0.20)
    score = delivery_score * 0.60 + drill_factor * 0.10 + scarcity_bonus
    return round(min(1.0, max(0.0, score)), 4)
