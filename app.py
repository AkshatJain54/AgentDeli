"""
AgentDeli — Gradio interactive UI.
Runs on port 7860. Never crashes — all exceptions are caught.
"""
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json
import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from delivery_env.env import DeliveryEnv
from delivery_env.generator import compute_greedy_action, build_circular_regions
from delivery_env.models import DeliveryAction

env = DeliveryEnv()
current_map_state: dict = {}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def generate_random_positions(n_orders: int, n_shops: int, n_riders: int):
    n_shops = min(n_shops, n_orders)
    orders = [(random.uniform(0.5, 9.5), random.uniform(0.5, 9.5)) for _ in range(n_orders)]
    shops = [(random.uniform(0.5, 9.5), random.uniform(0.5, 9.5)) for _ in range(n_shops)]
    riders = [(random.uniform(0.5, 9.5), random.uniform(0.5, 9.5)) for _ in range(n_riders)]
    return orders, shops, riders


def plot_map(
    orders,
    shops,
    riders,
    title: str = "Map",
    connections=None,
    delivered=None,
    undelivered=None,
    regions=None,
):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#16213e")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title(title, color="white", fontsize=14, pad=10)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.grid(True, alpha=0.2, color="white")

    undelivered_set = set(undelivered or [])

    # Draw circular regions
    if regions:
        for r in regions:
            circle = plt.Circle(
                (r["cx"], r["cy"]),
                r["radius"],
                fill=False,
                linestyle="--",
                color="#4ecdc4",
                alpha=0.4,
                linewidth=1.5,
            )
            ax.add_patch(circle)

    # Draw connections (rider → shop → order address)
    if connections:
        for conn in connections:
            color = conn.get("color", "#ffd700")
            pts = conn.get("points", [])
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                ax.plot(xs, ys, color=color, linewidth=1.5, alpha=0.8, zorder=3)

    # Orders
    for i, (x, y) in enumerate(orders):
        oid = f"order_{i}"
        color = "#ff6b6b" if oid in undelivered_set else "#00d4ff"
        ax.scatter(x, y, c=color, s=150, zorder=5, edgecolors="white", linewidths=1.5)
        ax.annotate(
            f"O{i+1}", (x, y), textcoords="offset points",
            xytext=(5, 5), color=color, fontsize=7, fontweight="bold",
        )

    # Shops
    for i, (x, y) in enumerate(shops):
        ax.scatter(x, y, c="#ff9f43", s=200, marker="s", zorder=5,
                   edgecolors="white", linewidths=1.5)
        ax.annotate(
            f"S{i+1}", (x, y), textcoords="offset points",
            xytext=(5, 5), color="#ff9f43", fontsize=7, fontweight="bold",
        )

    # Riders
    for i, (x, y) in enumerate(riders):
        ax.scatter(x, y, c="#55efc4", s=200, marker="*", zorder=5,
                   edgecolors="white", linewidths=1)
        ax.annotate(
            f"R{i+1}", (x, y), textcoords="offset points",
            xytext=(5, 5), color="#55efc4", fontsize=7, fontweight="bold",
        )

    # Legend
    legend_elements = [
        plt.scatter([], [], c="#00d4ff", s=80, label="Order (delivered)", edgecolors="white"),
        plt.scatter([], [], c="#ff6b6b", s=80, label="Order (undelivered)", edgecolors="white"),
        plt.scatter([], [], c="#ff9f43", s=100, marker="s", label="Shop", edgecolors="white"),
        plt.scatter([], [], c="#55efc4", s=100, marker="*", label="Rider", edgecolors="white"),
    ]
    ax.legend(
        handles=legend_elements, loc="upper right",
        facecolor="#1a1a2e", edgecolor="white", labelcolor="white", fontsize=8,
    )

    plt.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Gradio callbacks
# --------------------------------------------------------------------------- #

def refresh_map(n_orders: int, n_shops: int, n_riders: int):
    global current_map_state
    n_orders, n_shops, n_riders = int(n_orders), int(n_shops), int(n_riders)
    n_shops = min(n_shops, n_orders)
    orders, shops, riders = generate_random_positions(n_orders, n_shops, n_riders)
    current_map_state = {
        "orders": orders, "shops": shops, "riders": riders,
        "n_orders": n_orders, "n_shops": n_shops, "n_riders": n_riders,
    }
    fig = plot_map(
        orders, shops, riders,
        title=f"Generated Map — {n_orders} Orders | {n_shops} Shops | {n_riders} Riders",
    )
    return fig, f"✅ Map generated with {n_orders} orders, {n_shops} shops, {n_riders} riders. Click **Confirm & Run Agent** to start."


def run_agent(n_orders: int, n_shops: int, n_riders: int):
    global current_map_state
    try:
        n_orders, n_shops, n_riders = int(n_orders), int(n_shops), int(n_riders)
        n_shops = min(n_shops, n_orders)

        if not current_map_state:
            orders, shops, riders = generate_random_positions(n_orders, n_shops, n_riders)
            current_map_state = {
                "orders": orders, "shops": shops, "riders": riders,
                "n_orders": n_orders, "n_shops": n_shops, "n_riders": n_riders,
            }

        seed_pos = {
            "orders": current_map_state["orders"],
            "shops": current_map_state["shops"],
            "riders": current_map_state["riders"],
        }

        obs = env.reset(
            n_orders=current_map_state["n_orders"],
            n_shops=current_map_state["n_shops"],
            n_riders=current_map_state["n_riders"],
            seed_positions=seed_pos,
        )

        all_drill_maps = []
        done = False
        step = 0
        reward = None

        while not done and step < 15:
            step += 1
            greedy = compute_greedy_action(env._state)
            action = DeliveryAction(assignments=greedy)
            obs, reward, done, info = env.step(action)

            # Build connection lines: shop → order address
            connections = []
            for rider_id, assignment in greedy.items():
                shop_id = assignment.get("shop_id", "")
                order_ids = assignment.get("order_ids", [])
                shop_obj = next(
                    (s for s in env._state["shops"] if s.id == shop_id), None
                )
                if shop_obj:
                    for oid in order_ids:
                        order_obj = next(
                            (o for o in env._state["orders"] if o.id == oid), None
                        )
                        if order_obj:
                            connections.append({
                                "points": [
                                    (shop_obj.position.x, shop_obj.position.y),
                                    (order_obj.position.x, order_obj.position.y),
                                ],
                                "color": "#2ecc71" if oid in obs.delivered_orders else "#e74c3c",
                            })

            # Region circles for the map
            region_circles = [
                {"cx": r.center.x, "cy": r.center.y, "radius": r.radius}
                for r in env._state["order_regions"]
            ]

            fig = plot_map(
                [(o.position.x, o.position.y) for o in env._state["orders"]],
                [(s.position.x, s.position.y) for s in env._state["shops"]],
                [(r.position.x, r.position.y) for r in env._state["riders"]],
                title=(
                    f"Drill {step} — "
                    f"{reward.orders_delivered}/{reward.orders_total} Orders Delivered"
                ),
                connections=connections,
                delivered=obs.delivered_orders,
                undelivered=obs.undelivered_orders,
                regions=region_circles,
            )
            all_drill_maps.append(fig)

        if reward is None:
            return "❌ No steps executed.", None, None, None, "❌ Failed"

        s = env.state()
        stats = f"""
## 📊 Episode Results

| Metric | Value |
|--------|-------|
| **Difficulty** | {obs.difficulty.upper()} |
| **Orders Total** | {reward.orders_total} |
| **Orders Delivered** | {reward.orders_delivered} |
| **Accuracy** | {reward.accuracy:.1f}% |
| **Riders Input** | {s['n_riders']} |
| **Riders Used** | {reward.riders_used} |
| **Riders Saved** | {reward.riders_saved} |
| **Absolute Minimum Riders** | {obs.absolute_riders} |
| **Order Regions Formed** | {len(obs.order_regions)} |
| **Shop Regions Formed** | {len(obs.shop_regions)} |
| **Region Radius Used** | {s['radius_used']} km |
| **Number of Drills** | {reward.drills_taken} |
| **Episode Score** | {reward.episode_score:.4f} / 1.0 |
| **Step Reward** | {reward.value:.4f} |
"""
        first_map = all_drill_maps[0] if len(all_drill_maps) > 0 else None
        second_map = all_drill_maps[1] if len(all_drill_maps) > 1 else None
        third_map = all_drill_maps[2] if len(all_drill_maps) > 2 else None

        status = (
            f"✅ Agent completed {len(all_drill_maps)} drill(s). "
            f"Score: {reward.episode_score:.4f} | "
            f"Accuracy: {reward.accuracy:.1f}%"
        )
        return stats, first_map, second_map, third_map, status

    except Exception as e:
        import traceback
        err = traceback.format_exc()
        return (
            f"❌ Error: {str(e)}\n\n```\n{err}\n```",
            None, None, None,
            f"❌ Agent failed: {str(e)}",
        )


# --------------------------------------------------------------------------- #
# Gradio UI
# --------------------------------------------------------------------------- #

with gr.Blocks(
    title="AgentDeli — Delivery Routing AI",
    theme=gr.themes.Base(),
    css="""
        .gradio-container { font-family: 'Segoe UI', sans-serif; }
        #title-md h1 { font-size: 2rem; font-weight: 800; margin-bottom: 0.2rem; }
        #title-md p  { color: #aaa; margin-top: 0; }
    """,
) as demo:
    gr.Markdown(
        "# 🚚 AgentDeli — Adaptive Delivery Routing AI\n"
        "An adaptive AI agent that assigns delivery riders to shops and order addresses "
        "on a real 10×10 km city grid, with circular region clustering and dispute resolution.",
        elem_id="title-md",
    )

    with gr.Row():
        # Left panel — controls
        with gr.Column(scale=1, min_width=280):
            gr.Markdown("### ⚙️ Configuration")
            n_orders_slider = gr.Slider(
                2, 30, value=10, step=1, label="Number of Orders"
            )
            n_shops_slider = gr.Slider(
                2, 30, value=8, step=1,
                label="Number of Shops (capped at orders)",
            )
            n_riders_slider = gr.Slider(
                1, 30, value=6, step=1, label="Number of Riders"
            )
            gr.Markdown(
                "_Difficulty auto-selected based on rider count vs minimum needed._"
            )

            with gr.Row():
                refresh_btn = gr.Button(
                    "🔄 Generate / Refresh Map", variant="secondary", scale=1
                )
                run_btn = gr.Button(
                    "✅ Confirm & Run Agent", variant="primary", scale=1
                )

            status_text = gr.Textbox(
                label="Status",
                interactive=False,
                value="Click Generate Map to start.",
                lines=2,
            )

        # Right panel — map
        with gr.Column(scale=2):
            map_plot = gr.Plot(label="City Map — Pre-Run")

    # Stats
    stats_output = gr.Markdown(label="Episode Stats", value="")

    # Drill maps
    gr.Markdown("### 🗺️ Delivery Maps (one per drill)")
    with gr.Row():
        drill1_plot = gr.Plot(label="Drill 1")
        drill2_plot = gr.Plot(label="Drill 2")
        drill3_plot = gr.Plot(label="Drill 3 (if needed)")

    # Wire up buttons
    refresh_btn.click(
        fn=refresh_map,
        inputs=[n_orders_slider, n_shops_slider, n_riders_slider],
        outputs=[map_plot, status_text],
    )

    run_btn.click(
        fn=run_agent,
        inputs=[n_orders_slider, n_shops_slider, n_riders_slider],
        outputs=[stats_output, drill1_plot, drill2_plot, drill3_plot, status_text],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
