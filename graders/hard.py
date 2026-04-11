"""Hard task grader — scores 0.0 to 1.0"""


def grade(episode_data: dict) -> float:
    delivered = episode_data.get("orders_delivered", 0)
    total = episode_data.get("orders_total", 1)
    drills = episode_data.get("drills_taken", 1)
    abs_riders = episode_data.get("absolute_riders", 1)
    n_riders = episode_data.get("n_riders", 1)

    delivery_score = delivered / max(total, 1)
    scarcity_bonus = max(0.0, 1.0 - n_riders / max(abs_riders, 1)) * 0.3
    drill_penalty = max(0.0, 1.0 - (drills - 1) * 0.2)

    score = delivery_score * 0.6 + drill_penalty * 0.1 + scarcity_bonus
    return min(1.0, max(0.0, round(score, 4)))
