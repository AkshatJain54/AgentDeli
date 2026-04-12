"""
AgentDeli — Gradio Interactive UI.
City-based delivery routing AI agent.
Runs on port 7860.
"""
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import math
import os
import sys
import json
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from delivery_env.env import DeliveryEnv
from delivery_env.generator import (
    generate_random_positions,
    get_city_km_bounds,
    build_circular_regions,
    assign_riders_to_shops,
    euclidean_km,
)
from delivery_env.models import DeliveryAction

env = DeliveryEnv()
_map_state: dict = {}

CITY_LIST = ["Indore", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata"]


# ---------------------------------------------------------------------------
# Map rendering
# ---------------------------------------------------------------------------

def make_map_figure(
    orders_xy, shops_xy, riders_xy,
    city: str,
    title: str = "",
    or_regions=None,
    sr_regions=None,
    connections=None,
    delivered_ids=None,
    undelivered_ids=None,
    idle_rider_ids=None,
):
    bounds = get_city_km_bounds(city)
    W, H = bounds["width"], bounds["height"]

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#0f0f23")
    ax.set_xlim(-0.5, W + 0.5)
    ax.set_ylim(-0.5, H + 0.5)
    ax.set_xlabel("km (East-West)", color="white", fontsize=9)
    ax.set_ylabel("km (North-South)", color="white", fontsize=9)
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#444")
    ax.grid(True, alpha=0.15, color="white")
    ax.set_title(f"{city} — {title}", color="white", fontsize=14, pad=12)

    # City boundary rectangle
    rect = plt.Rectangle(
        (0, 0), W, H,
        fill=False, edgecolor="#ff6b6b", linewidth=2, linestyle="--", zorder=2,
    )
    ax.add_patch(rect)

    # Order regions (dashed cyan circles)
    if or_regions:
        for r in or_regions:
            c = plt.Circle(
                (r["cx"], r["cy"]), r["radius"],
                fill=True, facecolor="#00d4ff", alpha=0.07,
                edgecolor="#00d4ff", linewidth=1.5, linestyle="--", zorder=3,
            )
            ax.add_patch(c)

    # Shop regions (dashed orange circles)
    if sr_regions:
        for r in sr_regions:
            c = plt.Circle(
                (r["cx"], r["cy"]), r["radius"],
                fill=True, facecolor="#ff9f43", alpha=0.07,
                edgecolor="#ff9f43", linewidth=1.5, linestyle="--", zorder=3,
            )
            ax.add_patch(c)

    # Connection lines (rider → shop → order address)
    if connections:
        for conn in connections:
            pts = conn.get("points", [])
            color = conn.get("color", "#ffd700")
            if len(pts) >= 2:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.85, zorder=4,
                        solid_capstyle="round")
                # Arrow at destination
                ax.annotate(
                    "",
                    xy=(pts[-1][0], pts[-1][1]),
                    xytext=(pts[-2][0], pts[-2][1]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
                    zorder=5,
                )

    undelivered_set = set(undelivered_ids or [])
    idle_set = set(idle_rider_ids or [])

    # Plot orders
    for i, (x, y) in enumerate(orders_xy):
        oid = f"order_{i}"
        color = "#ff4757" if oid in undelivered_set else "#00d4ff"
        ax.scatter(x, y, c=color, s=180, zorder=6, edgecolors="white", linewidths=1.5, marker="o")
        ax.annotate(
            f"O{i + 1}", (x, y), xytext=(4, 4),
            textcoords="offset points", color=color, fontsize=7, fontweight="bold",
        )

    # Plot shops
    for i, (x, y) in enumerate(shops_xy):
        ax.scatter(x, y, c="#ff9f43", s=220, zorder=6, edgecolors="white", linewidths=1.5, marker="s")
        ax.annotate(
            f"S{i + 1}", (x, y), xytext=(4, 4),
            textcoords="offset points", color="#ff9f43", fontsize=7, fontweight="bold",
        )

    # Plot riders
    for i, (x, y) in enumerate(riders_xy):
        rid = f"rider_{i}"
        color = "#aaaaaa" if rid in idle_set else "#55efc4"
        ax.scatter(x, y, c=color, s=200, zorder=6, edgecolors="white", linewidths=1, marker="*")
        ax.annotate(
            f"R{i + 1}", (x, y), xytext=(4, 4),
            textcoords="offset points", color=color, fontsize=7, fontweight="bold",
        )

    # Legend
    legend_items = [
        mpatches.Patch(color="#00d4ff", label="Order (delivered/pending)"),
        mpatches.Patch(color="#ff4757", label="Order (undelivered)"),
        mpatches.Patch(color="#ff9f43", label="Shop"),
        mpatches.Patch(color="#55efc4", label="Rider (active)"),
        mpatches.Patch(color="#aaaaaa", label="Rider (idle)"),
    ]
    ax.legend(
        handles=legend_items, loc="upper right",
        facecolor="#1a1a2e", edgecolor="white", labelcolor="white", fontsize=8,
    )

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Gradio callback: generate map
# ---------------------------------------------------------------------------

def generate_map(city: str, n_orders, n_shops, n_riders):
    global _map_state
    try:
        n_orders = max(1, int(n_orders))
        n_shops = max(1, min(int(n_shops), n_orders))
        n_riders = max(1, int(n_riders))

        orders_xy = generate_random_positions(n_orders, city)
        shops_xy = generate_random_positions(n_shops, city)
        riders_xy = generate_random_positions(n_riders, city)

        _map_state = {
            "orders": orders_xy,
            "shops": shops_xy,
            "riders": riders_xy,
            "city": city,
            "n_orders": n_orders,
            "n_shops": n_shops,
            "n_riders": n_riders,
        }

        fig = make_map_figure(
            orders_xy, shops_xy, riders_xy, city,
            title=f"{n_orders} Orders | {n_shops} Shops | {n_riders} Riders",
        )
        return fig, (
            f"✅ Map generated for {city} — "
            f"{n_orders} orders, {n_shops} shops, {n_riders} riders. "
            f"Click Refresh for different positions, or Confirm to run the agent."
        )
    except Exception as e:
        import traceback
        return None, f"❌ Error generating map: {e}\n{traceback.format_exc()}"


# ---------------------------------------------------------------------------
# Gradio callback: run agent
# ---------------------------------------------------------------------------

def run_agent(city: str, n_orders, n_shops, n_riders):
    global _map_state
    try:
        n_orders = max(1, int(n_orders))
        n_shops = max(1, min(int(n_shops), n_orders))
        n_riders = max(1, int(n_riders))

        # Use existing map state if city/counts match, else regenerate
        if (not _map_state
                or _map_state.get("city") != city
                or _map_state.get("n_orders") != n_orders
                or _map_state.get("n_shops") != n_shops
                or _map_state.get("n_riders") != n_riders):
            generate_map(city, n_orders, n_shops, n_riders)

        orders_xy = _map_state["orders"]
        shops_xy = _map_state["shops"]
        riders_xy = _map_state["riders"]

        seed = {
            "orders": orders_xy,
            "shops": shops_xy,
            "riders": riders_xy,
        }

        obs = env.reset(
            n_orders=n_orders, n_shops=n_shops, n_riders=n_riders,
            city=city, seed_positions=seed,
        )

        # Lookup maps
        order_id_to_xy = {f"order_{i}": xy for i, xy in enumerate(orders_xy)}
        shop_id_to_xy = {f"shop_{i}": xy for i, xy in enumerate(shops_xy)}
        rider_id_to_xy = {f"rider_{i}": xy for i, xy in enumerate(riders_xy)}

        COLORS = [
            "#ffd700", "#ff6b81", "#7bed9f", "#70a1ff",
            "#eccc68", "#ff4757", "#2ed573", "#a29bfe",
            "#fd79a8", "#00cec9", "#fdcb6e", "#e17055",
        ]

        drill_maps = []
        done = False
        step = 0
        last_reward = None

        while not done and step < 25:
            step += 1

            # Greedy dispatch
            assignments = env.compute_action_from_state()
            action = DeliveryAction(assignments=assignments)
            obs, reward, done, info = env.step(action)
            last_reward = reward

            # Build connection lines for this drill
            connections = []
            for ci, (rid, asgn) in enumerate(assignments.items()):
                sid = asgn.get("shop_id", "")
                oids = asgn.get("order_ids", [])
                if not sid:
                    continue
                color = COLORS[ci % len(COLORS)]

                # Rider position: from env state (may be delivered-order-position in later drills)
                rider_obj = next((r for r in env._state["riders"] if r.id == rid), None)
                r_xy = (rider_obj.position.x, rider_obj.position.y) if rider_obj else None

                shop_obj = next((s for s in env._state["shops"] if s.id == sid), None)
                s_xy = (shop_obj.position.x, shop_obj.position.y) if shop_obj else None

                if r_xy and s_xy:
                    connections.append({"points": [r_xy, s_xy], "color": color})

                for oid in oids:
                    o_xy = order_id_to_xy.get(oid)
                    if s_xy and o_xy:
                        connections.append({"points": [s_xy, o_xy], "color": color})

            # Idle riders: in state but not in this drill's assignments
            idle_rids = [
                r.id for r in env._state["riders"]
                if r.id not in assignments
                or not assignments.get(r.id, {}).get("shop_id")
            ]

            # Current rider xy for display
            current_riders_xy = [
                (r.position.x, r.position.y) for r in env._state["riders"]
            ]

            # Build region circles from env state
            or_circles = [
                {"cx": r.center.x, "cy": r.center.y, "radius": r.radius}
                for r in env._state["order_regions"]
            ]
            sr_circles = [
                {"cx": r.center.x, "cy": r.center.y, "radius": r.radius}
                for r in env._state["shop_regions"]
            ]

            fig = make_map_figure(
                orders_xy, shops_xy, current_riders_xy, city,
                title=f"Drill {step} — {reward.orders_delivered}/{reward.orders_total} Delivered",
                or_regions=or_circles,
                sr_regions=sr_circles,
                connections=connections,
                delivered_ids=list(obs.delivered_orders),
                undelivered_ids=list(obs.undelivered_orders),
                idle_rider_ids=idle_rids,
            )
            drill_maps.append(fig)

        if last_reward is None:
            import pandas as pd
            empty = pd.DataFrame([["Error", "No steps executed"]], columns=["Metric", "Value"])
            return empty, None, None, None, None, None, "❌ No steps executed."

        lr = last_reward
        s_info = env.state()
        import pandas as pd
        stats_rows = [
            ["Difficulty",                   obs.difficulty.upper()],
            ["City",                         city],
            ["Orders Total",                 lr.orders_total],
            ["Orders Delivered",             lr.orders_delivered],
            ["Accuracy",                     f"{lr.accuracy:.1f}%"],
            ["Riders Input",                 s_info["n_riders"]],
            ["Riders Used",                  lr.riders_used],
            ["Riders Saved",                 lr.riders_saved],
            ["Absolute Min Riders Needed",   obs.absolute_riders],
            ["Order Regions Formed",         len(obs.order_regions)],
            ["Shop Regions Formed",          len(obs.shop_regions)],
            ["Region Radius Used",           f"{s_info['radius_used']} km"],
            ["Number of Drills",             lr.drills_taken],
            ["Episode Score",                f"{lr.episode_score:.4f} / 1.0"],
            ["Step Reward (last)",           f"{lr.value:.4f}"],
        ]
        stats_df = pd.DataFrame(stats_rows, columns=["Metric", "Value"])

        # Pad to exactly 5 drill maps
        maps = (drill_maps + [None] * 5)[:5]

        status = (
            f"✅ Agent completed {lr.drills_taken} drill(s). "
            f"Score: {lr.episode_score:.4f} | Accuracy: {lr.accuracy:.1f}%"
        )
        return stats_df, maps[0], maps[1], maps[2], maps[3], maps[4], status

    except Exception as e:
        import traceback
        import pandas as pd
        err = traceback.format_exc()
        empty = pd.DataFrame([["Error", str(e)]], columns=["Metric", "Value"])
        return empty, None, None, None, None, None, f"❌ Agent error: {e}"


# ---------------------------------------------------------------------------
# Build Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(
    title="AgentDeli — Adaptive Delivery Routing AI",
    theme=gr.themes.Base(),
    css="""
        body { font-family: 'Segoe UI', Arial, sans-serif; }
        #header h1 { font-size: 2rem; font-weight: 800; }
        #header p  { color: #aaa; margin-top: 0; }
        .gr-button-primary { font-weight: 700; font-size: 1rem; }
    """,
) as demo:
    gr.Markdown(
        "# 🚚 AgentDeli — Adaptive Delivery Routing AI Agent\n"
        "*AI agent assigns delivery riders to shops and order addresses across real Indian cities*",
        elem_id="header",
    )

    with gr.Row():
        # ---- Left panel: controls ----
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("### 🏙️ Select City")
            city_radio = gr.Radio(
                choices=CITY_LIST,
                value="Indore",
                label="City",
            )

            gr.Markdown("### 📦 Input Parameters")
            n_orders_input = gr.Number(
                value=10, label="Number of Orders (min 1)", precision=0, minimum=1,
            )
            n_shops_input = gr.Number(
                value=10, label="Number of Shops (min 1, max = orders)", precision=0, minimum=1,
            )
            n_riders_input = gr.Number(
                value=10, label="Number of Riders (min 1)", precision=0, minimum=1,
            )

            gr.Markdown(
                "_Difficulty is auto-selected based on rider count vs minimum needed._\n\n"
                "_Refresh as many times as you like for different random layouts._"
            )

            with gr.Row():
                gen_btn = gr.Button("🔄 Generate / Refresh Map", variant="secondary", size="lg")
                run_btn = gr.Button("✅ Confirm & Run Agent", variant="primary", size="lg")

            status_box = gr.Textbox(
                label="Status",
                interactive=False,
                value="Select a city and enter inputs, then click Generate Map.",
                lines=3,
            )

        # ---- Right panel: pre-run map ----
        with gr.Column(scale=2):
            map_plot = gr.Plot(label="City Map")

    gr.Markdown("---")
    gr.Markdown("## 📊 Episode Results")
    stats_table = gr.Dataframe(
        label="Stats",
        headers=["Metric", "Value"],
        interactive=False,
        wrap=True,
    )

    gr.Markdown("## 🗺️ Delivery Maps (one per drill)")
    with gr.Row():
        drill1 = gr.Plot(label="Drill 1")
        drill2 = gr.Plot(label="Drill 2")
    with gr.Row():
        drill3 = gr.Plot(label="Drill 3")
        drill4 = gr.Plot(label="Drill 4")
    drill5 = gr.Plot(label="Drill 5+")

    # Wire up buttons
    gen_btn.click(
        fn=generate_map,
        inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
        outputs=[map_plot, status_box],
    )

    run_btn.click(
        fn=run_agent,
        inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
        outputs=[stats_table, drill1, drill2, drill3, drill4, drill5, status_box],
    )

    # Auto-load Indore map on startup
    demo.load(
        fn=generate_map,
        inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
        outputs=[map_plot, status_box],
    )


if __name__ == "__main__":
    (Get-Content app.py) -replace 'demo\.launch\(server_name="0\.0\.0\.0", server_port=7860, share=False\)', 'demo.launch()' | Set-Content app.py
