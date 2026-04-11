"""Super Hard task grader — scores 0.0 to 1.0.
Any delivery in super_hard is an achievement given severe rider scarcity."""


def grade(episode_data: dict) -> float:
    delivered = episode_data.get("orders_delivered", 0)
    total = episode_data.get("orders_total", 1)
    drills = episode_data.get("drills_taken", 1)

    delivery_score = delivered / max(total, 1)
    completion_bonus = 0.4 if delivered >= total else 0.0
    drill_factor = max(0.0, 1.0 - (drills - 1) * 0.1)

    score = delivery_score * 0.5 + completion_bonus + drill_factor * 0.1
    return min(1.0, max(0.0, round(score, 4)))
