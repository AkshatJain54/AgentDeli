import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_env_ok = False
_import_err_msg = ""
env = None
generate_random_positions = None
get_city_km_bounds = None
DeliveryAction = None

try:
    from delivery_env.env import DeliveryEnv
    from delivery_env.generator import (
        generate_random_positions,
        get_city_km_bounds,
        assign_riders_to_shops,
        euclidean_km,
    )
    from delivery_env.models import DeliveryAction
    env = DeliveryEnv()
    _env_ok = True
except Exception as _e:
    import traceback
    _import_err_msg = traceback.format_exc()

import gradio as gr

CITY_LIST = ["Indore", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata"]
_map_state = {}

# Fallback city bounds if generator fails
_FALLBACK_BOUNDS = {"Indore": (27.7, 24.7), "Mumbai": (27.3, 49.7), "Delhi": (55.5, 55.5),
                    "Bengaluru": (33.3, 33.3), "Chennai": (22.2, 38.5), "Hyderabad": (27.7, 27.7),
                    "Kolkata": (27.7, 27.7)}


def _get_bounds(city):
    try:
        b = get_city_km_bounds(city)
        return b["width"], b["height"]
    except Exception:
        w, h = _FALLBACK_BOUNDS.get(city, (30.0, 30.0))
        return w, h


def _random_positions_fallback(n, W, H):
    import random
    return [(random.uniform(0.5, W - 0.5), random.uniform(0.5, H - 0.5)) for _ in range(n)]


def make_map_figure(orders_xy, shops_xy, riders_xy, city, title="",
                    or_regions=None, sr_regions=None, connections=None,
                    delivered_ids=None, undelivered_ids=None, idle_rider_ids=None):
    try:
        W, H = _get_bounds(city)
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
        ax.set_title(city + " - " + title, color="white", fontsize=14, pad=12)
        rect = plt.Rectangle((0, 0), W, H, fill=False, edgecolor="#ff6b6b",
                              linewidth=2, linestyle="--", zorder=2)
        ax.add_patch(rect)

        if or_regions:
            for r in or_regions:
                try:
                    c = plt.Circle((r["cx"], r["cy"]), r["radius"], fill=True,
                                   facecolor="#00d4ff", alpha=0.07, edgecolor="#00d4ff",
                                   linewidth=1.5, linestyle="--", zorder=3)
                    ax.add_patch(c)
                except Exception:
                    pass

        if sr_regions:
            for r in sr_regions:
                try:
                    c = plt.Circle((r["cx"], r["cy"]), r["radius"], fill=True,
                                   facecolor="#ff9f43", alpha=0.07, edgecolor="#ff9f43",
                                   linewidth=1.5, linestyle="--", zorder=3)
                    ax.add_patch(c)
                except Exception:
                    pass

        if connections:
            for conn in connections:
                try:
                    pts = conn.get("points", [])
                    color = conn.get("color", "#ffd700")
                    if len(pts) >= 2:
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.85,
                                zorder=4, solid_capstyle="round")
                except Exception:
                    pass

        undelivered_set = set(undelivered_ids or [])
        idle_set = set(idle_rider_ids or [])

        for i, (x, y) in enumerate(orders_xy):
            try:
                oid = "order_" + str(i)
                color = "#ff4757" if oid in undelivered_set else "#00d4ff"
                ax.scatter(x, y, c=color, s=180, zorder=6, edgecolors="white", linewidths=1.5, marker="o")
                ax.annotate("O" + str(i + 1), (x, y), xytext=(4, 4),
                            textcoords="offset points", color=color, fontsize=7, fontweight="bold")
            except Exception:
                pass

        for i, (x, y) in enumerate(shops_xy):
            try:
                ax.scatter(x, y, c="#ff9f43", s=220, zorder=6, edgecolors="white", linewidths=1.5, marker="s")
                ax.annotate("S" + str(i + 1), (x, y), xytext=(4, 4),
                            textcoords="offset points", color="#ff9f43", fontsize=7, fontweight="bold")
            except Exception:
                pass

        for i, (x, y) in enumerate(riders_xy):
            try:
                rid = "rider_" + str(i)
                color = "#aaaaaa" if rid in idle_set else "#55efc4"
                ax.scatter(x, y, c=color, s=200, zorder=6, edgecolors="white", linewidths=1, marker="*")
                ax.annotate("R" + str(i + 1), (x, y), xytext=(4, 4),
                            textcoords="offset points", color=color, fontsize=7, fontweight="bold")
            except Exception:
                pass

        legend_items = [
            mpatches.Patch(color="#00d4ff", label="Order (delivered/pending)"),
            mpatches.Patch(color="#ff4757", label="Order (undelivered)"),
            mpatches.Patch(color="#ff9f43", label="Shop"),
            mpatches.Patch(color="#55efc4", label="Rider (active)"),
            mpatches.Patch(color="#aaaaaa", label="Rider (idle)"),
        ]
        ax.legend(handles=legend_items, loc="upper right",
                  facecolor="#1a1a2e", edgecolor="white", labelcolor="white", fontsize=8)
        plt.tight_layout()
        return fig
    except Exception as e:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "Map error: " + str(e), ha="center", va="center",
                transform=ax.transAxes, color="red", fontsize=10, wrap=True)
        return fig


def generate_map(city, n_orders, n_shops, n_riders):
    global _map_state
    try:
        n_orders = max(1, int(float(str(n_orders))))
        n_shops = max(1, min(int(float(str(n_shops))), n_orders))
        n_riders = max(1, int(float(str(n_riders))))

        W, H = _get_bounds(city)

        if _env_ok and generate_random_positions is not None:
            orders_xy = generate_random_positions(n_orders, city)
            shops_xy = generate_random_positions(n_shops, city)
            riders_xy = generate_random_positions(n_riders, city)
        else:
            orders_xy = _random_positions_fallback(n_orders, W, H)
            shops_xy = _random_positions_fallback(n_shops, W, H)
            riders_xy = _random_positions_fallback(n_riders, W, H)

        _map_state = {
            "orders": orders_xy, "shops": shops_xy, "riders": riders_xy,
            "city": city, "n_orders": n_orders, "n_shops": n_shops, "n_riders": n_riders,
        }

        fig = make_map_figure(
            orders_xy, shops_xy, riders_xy, city,
            title=str(n_orders) + " Orders | " + str(n_shops) + " Shops | " + str(n_riders) + " Riders",
        )

        if not _env_ok:
            msg = "MAP SHOWN (demo mode). Agent import error:\n" + _import_err_msg[:300]
        else:
            msg = "Map ready for " + city + ". Click Refresh for new layout, or Confirm to run agent."
        return fig, msg
    except Exception as e:
        import traceback
        return None, "Map error: " + str(e) + "\n" + traceback.format_exc()


def run_agent(city, n_orders, n_shops, n_riders):
    global _map_state
    import pandas as pd

    if not _env_ok or env is None:
        fig, msg = generate_map(city, n_orders, n_shops, n_riders)
        err_df = pd.DataFrame(
            [["Status", "Agent not available"],
             ["Reason", _import_err_msg[:500] if _import_err_msg else "Unknown import error"]],
            columns=["Metric", "Value"]
        )
        return err_df, fig, None, None, None, None, "Agent unavailable: " + _import_err_msg[:200]

    try:
        n_orders = max(1, int(float(str(n_orders))))
        n_shops = max(1, min(int(float(str(n_shops))), n_orders))
        n_riders = max(1, int(float(str(n_riders))))

        if (not _map_state or _map_state.get("city") != city
                or _map_state.get("n_orders") != n_orders
                or _map_state.get("n_shops") != n_shops
                or _map_state.get("n_riders") != n_riders):
            generate_map(city, n_orders, n_shops, n_riders)

        orders_xy = _map_state["orders"]
        shops_xy = _map_state["shops"]
        riders_xy = _map_state["riders"]

        obs = env.reset(
            n_orders=n_orders, n_shops=n_shops, n_riders=n_riders, city=city,
            seed_positions={"orders": orders_xy, "shops": shops_xy, "riders": riders_xy},
        )

        order_id_to_xy = {"order_" + str(i): xy for i, xy in enumerate(orders_xy)}
        COLORS = ["#ffd700", "#ff6b81", "#7bed9f", "#70a1ff", "#eccc68",
                  "#ff4757", "#2ed573", "#a29bfe", "#fd79a8", "#00cec9"]

        drill_maps = []
        done = False
        step = 0
        last_reward = None

        while not done and step < 25:
            step += 1
            try:
                assignments = env.compute_action_from_state()
            except Exception as ae:
                assignments = {}

            try:
                action = DeliveryAction(assignments=assignments)
                obs, reward, done, info = env.step(action)
                last_reward = reward
            except Exception as se:
                import traceback
                return (pd.DataFrame([["Step Error", str(se)]], columns=["Metric", "Value"]),
                        None, None, None, None, None, "Step error: " + str(se))

            connections = []
            try:
                for ci, (rid, asgn) in enumerate(assignments.items()):
                    sid = asgn.get("shop_id", "")
                    oids = asgn.get("order_ids", [])
                    if not sid:
                        continue
                    color = COLORS[ci % len(COLORS)]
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
            except Exception:
                pass

            try:
                idle_rids = [r.id for r in env._state["riders"]
                             if r.id not in assignments or not assignments.get(r.id, {}).get("shop_id")]
                current_riders_xy = [(r.position.x, r.position.y) for r in env._state["riders"]]
                or_circles = [{"cx": r.center.x, "cy": r.center.y, "radius": r.radius}
                              for r in env._state["order_regions"]]
                sr_circles = [{"cx": r.center.x, "cy": r.center.y, "radius": r.radius}
                              for r in env._state["shop_regions"]]
            except Exception:
                idle_rids = []
                current_riders_xy = riders_xy
                or_circles = []
                sr_circles = []

            fig = make_map_figure(
                orders_xy, shops_xy, current_riders_xy, city,
                title="Drill " + str(step) + " - " + str(reward.orders_delivered) + "/" + str(reward.orders_total) + " Delivered",
                or_regions=or_circles, sr_regions=sr_circles, connections=connections,
                delivered_ids=list(obs.delivered_orders),
                undelivered_ids=list(obs.undelivered_orders),
                idle_rider_ids=idle_rids,
            )
            drill_maps.append(fig)
            plt.close("all")

        if last_reward is None:
            return (pd.DataFrame([["Error", "No steps executed"]], columns=["Metric", "Value"]),
                    None, None, None, None, None, "No steps executed.")

        lr = last_reward
        try:
            s_info = env.state()
            radius_used = str(s_info.get("radius_used", "?")) + " km"
            n_riders_used = s_info.get("n_riders", n_riders)
        except Exception:
            radius_used = "?"
            n_riders_used = n_riders

        stats_rows = [
            ["Difficulty", obs.difficulty.upper()],
            ["City", city],
            ["Orders Total", lr.orders_total],
            ["Orders Delivered", lr.orders_delivered],
            ["Accuracy", str(round(lr.accuracy, 1)) + "%"],
            ["Riders Input", n_riders_used],
            ["Riders Used", lr.riders_used],
            ["Riders Saved", lr.riders_saved],
            ["Absolute Min Riders Needed", obs.absolute_riders],
            ["Order Regions Formed", len(obs.order_regions)],
            ["Shop Regions Formed", len(obs.shop_regions)],
            ["Region Radius Used", radius_used],
            ["Number of Drills", lr.drills_taken],
            ["Episode Score", str(round(lr.episode_score, 4)) + " / 1.0"],
            ["Step Reward (last)", str(round(lr.value, 4))],
        ]
        maps = (drill_maps + [None] * 5)[:5]
        status = ("Agent completed " + str(lr.drills_taken) + " drill(s). Score: "
                  + str(round(lr.episode_score, 4)) + " | Accuracy: "
                  + str(round(lr.accuracy, 1)) + "%")
        return (pd.DataFrame(stats_rows, columns=["Metric", "Value"]),
                maps[0], maps[1], maps[2], maps[3], maps[4], status)

    except Exception as e:
        import traceback
        err = traceback.format_exc()
        return (pd.DataFrame([["Error", str(e)[:300]], ["Traceback", err[:500]]], columns=["Metric", "Value"]),
                None, None, None, None, None, "Agent error: " + str(e))


with gr.Blocks(title="AgentDeli") as demo:
    gr.Markdown("# AgentDeli - Adaptive Delivery Routing AI Agent\n*AI agent assigns delivery riders across real Indian cities*")

    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("### Select City")
            city_radio = gr.Radio(choices=CITY_LIST, value="Indore", label="City")
            gr.Markdown("### Input Parameters")
            n_orders_input = gr.Number(value=10, label="Number of Orders (min 1)", precision=0, minimum=1)
            n_shops_input = gr.Number(value=10, label="Number of Shops (min 1, max = orders)", precision=0, minimum=1)
            n_riders_input = gr.Number(value=10, label="Number of Riders (min 1)", precision=0, minimum=1)
            with gr.Row():
                gen_btn = gr.Button("Generate / Refresh Map", variant="secondary", size="lg")
                run_btn = gr.Button("Confirm and Run Agent", variant="primary", size="lg")
            status_box = gr.Textbox(label="Status", interactive=False,
                                    value="Select a city and enter inputs, then click Generate Map.", lines=4)
        with gr.Column(scale=2):
            map_plot = gr.Plot(label="City Map")

    gr.Markdown("---")
    gr.Markdown("## Episode Results")
    stats_table = gr.Dataframe(label="Stats", headers=["Metric", "Value"], interactive=False, wrap=True)
    gr.Markdown("## Delivery Maps (one per drill)")
    with gr.Row():
        drill1 = gr.Plot(label="Drill 1")
        drill2 = gr.Plot(label="Drill 2")
    with gr.Row():
        drill3 = gr.Plot(label="Drill 3")
        drill4 = gr.Plot(label="Drill 4")
    drill5 = gr.Plot(label="Drill 5+")

    gen_btn.click(fn=generate_map,
                  inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
                  outputs=[map_plot, status_box])
    run_btn.click(fn=run_agent,
                  inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
                  outputs=[stats_table, drill1, drill2, drill3, drill4, drill5, status_box])
    demo.load(fn=generate_map,
              inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
              outputs=[map_plot, status_box])

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )