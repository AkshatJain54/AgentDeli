"""Easy task grader — scores 0.0 to 1.0"""


def grade(episode_data: dict) -> float:
    delivered = episode_data.get("orders_delivered", 0)
    total = episode_data.get("orders_total", 1)
    riders_used = episode_data.get("riders_used", 0)
    n_riders = episode_data.get("n_riders", 1)
    drills = episode_data.get("drills_taken", 1)

    delivery_score = delivered / max(total, 1)
    efficiency_score = max(0.0, 1.0 - (riders_used / max(n_riders, 1)))
    drill_penalty = max(0.0, 1.0 - (drills - 1) * 0.1)

    score = delivery_score * 0.7 + efficiency_score * 0.2 + drill_penalty * 0.1
    return min(1.0, max(0.0, round(score, 4)))
