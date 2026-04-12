# Jinja2 monkey-patch -- fixes unhashable dict bug in Gradio 4.x
import weakref

def _patch_jinja2():
    try:
        from jinja2.environment import Environment
        _orig = Environment._load_template

        def _safe_load_template(self, name, globals=None):
            try:
                return _orig(self, name, globals)
            except TypeError:
                cache_key = (weakref.ref(self), name)
                if self.cache is not None:
                    try:
                        t = self.cache.get(cache_key)
                        if t is not None:
                            return t
                    except Exception:
                        pass
                try:
                    merged = self.make_globals(globals or {})
                except Exception:
                    merged = globals or {}
                template = self.loader.load(self, name, merged)
                if self.cache is not None:
                    try:
                        self.cache[cache_key] = template
                    except Exception:
                        pass
                return template

        Environment._load_template = _safe_load_template
    except Exception:
        pass

_patch_jinja2()

# ---- standard imports ----
import os
import sys
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from delivery_env.generator import (
    get_city_km_bounds,
    generate_random_positions,
    euclidean_km,
    build_circular_regions,
    compute_absolute_riders,
    decide_difficulty,
    run_delivery_drill,
)

import gradio as gr

CITY_LIST = ["Indore", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata"]

DIFFICULTY_COLORS = {
    "easy": "#00ff88",
    "medium": "#ffdd00",
    "hard": "#ff8800",
    "super_hard": "#ff2244",
}

DIFFICULTY_LABELS = {
    "easy": "EASY (radius 1.0 km)",
    "medium": "MEDIUM (radius 1.5 km)",
    "hard": "HARD (radius 2.0 km)",
    "super_hard": "SUPER HARD (radius 2.5 km)",
}

RIDER_COLORS = [
    "#ffd700", "#ff6b81", "#7bed9f", "#70a1ff", "#eccc68",
    "#ff4757", "#2ed573", "#a29bfe", "#fd79a8", "#00cec9",
    "#e17055", "#74b9ff", "#55efc4", "#fdcb6e", "#6c5ce7",
]

_map_state = {}


def _get_bounds(city):
    try:
        b = get_city_km_bounds(city)
        return b["width"], b["height"]
    except Exception:
        return 30.0, 30.0


def _dark_axis(ax, fig, W, H):
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")
    ax.set_xlim(-1, W + 1)
    ax.set_ylim(-1, H + 1)
    ax.set_xlabel("km (West -> East)", color="#8b949e", fontsize=9)
    ax.set_ylabel("km (South -> North)", color="#8b949e", fontsize=9)
    ax.tick_params(colors="#8b949e")
    for sp in ax.spines.values():
        sp.set_edgecolor("#30363d")
    ax.grid(True, alpha=0.1, color="#8b949e", linestyle="--")
    rect = plt.Rectangle((0, 0), W, H, fill=False, edgecolor="#ff6b6b",
                          linewidth=2.5, linestyle="--", zorder=2)
    ax.add_patch(rect)


def make_initial_map(orders_xy, shops_xy, riders_xy, city, n_orders, n_shops, n_riders):
    try:
        W, H = _get_bounds(city)
        fig, ax = plt.subplots(figsize=(14, 10))
        _dark_axis(ax, fig, W, H)
        ax.set_title(city + " - " + str(n_orders) + " Orders | " + str(n_shops) +
                     " Shops | " + str(n_riders) + " Riders",
                     color="white", fontsize=15, fontweight="bold", pad=15)

        for i, (x, y) in enumerate(orders_xy):
            ax.scatter(x, y, c="#00d4ff", s=200, zorder=6, edgecolors="white",
                       linewidths=1.5, marker="o", alpha=0.9)
            ax.annotate("O" + str(i + 1), (x, y), xytext=(5, 5), textcoords="offset points",
                        color="#00d4ff", fontsize=7, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        for i, (x, y) in enumerate(shops_xy):
            ax.scatter(x, y, c="#ff9f43", s=250, zorder=6, edgecolors="white",
                       linewidths=1.5, marker="s", alpha=0.9)
            ax.annotate("S" + str(i + 1), (x, y), xytext=(5, 5), textcoords="offset points",
                        color="#ff9f43", fontsize=7, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        for i, (x, y) in enumerate(riders_xy):
            ax.scatter(x, y, c="#55efc4", s=280, zorder=6, edgecolors="white",
                       linewidths=1.2, marker="*", alpha=0.9)
            ax.annotate("R" + str(i + 1), (x, y), xytext=(5, 5), textcoords="offset points",
                        color="#55efc4", fontsize=7, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        legend_items = [
            mpatches.Patch(color="#00d4ff", label="Order Address (" + str(n_orders) + ")"),
            mpatches.Patch(color="#ff9f43", label="Shop (" + str(n_shops) + ")"),
            mpatches.Patch(color="#55efc4", label="Rider (" + str(n_riders) + ")"),
        ]
        ax.legend(handles=legend_items, loc="upper right",
                  facecolor="#161b22", edgecolor="#30363d",
                  labelcolor="white", fontsize=9, framealpha=0.9)
        plt.tight_layout()
        return fig
    except Exception as e:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor("#0d1117")
        ax.text(0.5, 0.5, "Map error: " + str(e), ha="center", va="center",
                transform=ax.transAxes, color="red", fontsize=10)
        return fig


def make_drill_map(orders_xy, shops_xy, riders_xy, city, drill_num,
                   delivered_local, undelivered_local, rider_asgn,
                   idle_rids, or_regions, sr_regions, radius,
                   difficulty, n_total_orders):
    try:
        W, H = _get_bounds(city)
        fig, ax = plt.subplots(figsize=(14, 10))
        _dark_axis(ax, fig, W, H)

        diff_color = DIFFICULTY_COLORS.get(difficulty, "#ffffff")
        n_del = len(delivered_local)
        ax.set_title(
            city + " - Drill " + str(drill_num) + " | " +
            DIFFICULTY_LABELS.get(difficulty, difficulty) + " | " +
            str(n_del) + "/" + str(n_total_orders) + " Delivered",
            color=diff_color, fontsize=13, fontweight="bold", pad=15,
        )

        # Order regions -- cyan dashed circles with OR label
        for ridx, r in enumerate(or_regions or []):
            try:
                c = plt.Circle((r["cx"], r["cy"]), r["radius"],
                               fill=True, facecolor="#00d4ff", alpha=0.06,
                               edgecolor="#00d4ff", linewidth=2.5, linestyle="--", zorder=3)
                ax.add_patch(c)
                ax.text(r["cx"], r["cy"],
                        "OR" + str(ridx + 1) + "\n(" + str(len(r["members"])) + " orders)",
                        ha="center", va="center", color="#00d4ff", fontsize=6,
                        alpha=0.85, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="black")])
            except Exception:
                pass

        # Shop regions -- orange dotted circles with SR label
        for ridx, r in enumerate(sr_regions or []):
            try:
                c = plt.Circle((r["cx"], r["cy"]), r["radius"],
                               fill=True, facecolor="#ff9f43", alpha=0.06,
                               edgecolor="#ff9f43", linewidth=2.5, linestyle=":", zorder=3)
                ax.add_patch(c)
                ax.text(r["cx"], r["cy"],
                        "SR" + str(ridx + 1) + "\n(" + str(len(r["members"])) + " shops)",
                        ha="center", va="center", color="#ff9f43", fontsize=6,
                        alpha=0.85, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="black")])
            except Exception:
                pass

        # Delivery connections: rider -> shop -> order
        for rider_idx, info in (rider_asgn or {}).items():
            color = RIDER_COLORS[rider_idx % len(RIDER_COLORS)]
            if rider_idx >= len(riders_xy):
                continue
            r_xy = riders_xy[rider_idx]

            for shop_idx in info.get("shops", []):
                if shop_idx < len(shops_xy):
                    s_xy = shops_xy[shop_idx]
                    # Rider -> Shop: thick solid arrow
                    ax.annotate("", xy=s_xy, xytext=r_xy,
                                arrowprops=dict(arrowstyle="-|>", color=color,
                                               lw=2.5, mutation_scale=15), zorder=5)
                    # Shop -> each order: dashed line
                    for order_idx in info.get("orders", []):
                        if order_idx < len(orders_xy):
                            o_xy = orders_xy[order_idx]
                            ax.plot([s_xy[0], o_xy[0]], [s_xy[1], o_xy[1]],
                                    color=color, linewidth=1.8, alpha=0.85,
                                    linestyle="--", zorder=4)

        # Orders
        for i, (x, y) in enumerate(orders_xy):
            if i in (undelivered_local or []):
                color = "#ff4757"
                marker = "X"
                sz = 240
            else:
                color = "#00d4ff"
                marker = "o"
                sz = 180
            ax.scatter(x, y, c=color, s=sz, zorder=7, edgecolors="white",
                       linewidths=1.5, marker=marker, alpha=0.95)
            ax.annotate("O" + str(i + 1), (x, y), xytext=(5, 5), textcoords="offset points",
                        color=color, fontsize=7, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        # Shops
        for i, (x, y) in enumerate(shops_xy):
            ax.scatter(x, y, c="#ff9f43", s=250, zorder=7, edgecolors="white",
                       linewidths=1.5, marker="s", alpha=0.95)
            ax.annotate("S" + str(i + 1), (x, y), xytext=(5, 5), textcoords="offset points",
                        color="#ff9f43", fontsize=7, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        # Riders
        for i, (x, y) in enumerate(riders_xy):
            is_idle = i in (idle_rids or [])
            color = "#636e72" if is_idle else RIDER_COLORS[i % len(RIDER_COLORS)]
            marker = "X" if is_idle else "*"
            ax.scatter(x, y, c=color, s=300, zorder=7, edgecolors="white",
                       linewidths=1.2, marker=marker, alpha=0.95)
            label = "R" + str(i + 1) + "(idle)" if is_idle else "R" + str(i + 1)
            ax.annotate(label, (x, y), xytext=(5, 5), textcoords="offset points",
                        color=color, fontsize=7, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        legend_items = [
            mpatches.Patch(color="#00d4ff", label="Order delivered"),
            mpatches.Patch(color="#ff4757", label="Order undelivered"),
            mpatches.Patch(color="#ff9f43", label="Shop"),
            mpatches.Patch(color="#55efc4", label="Rider active"),
            mpatches.Patch(color="#636e72", label="Rider idle"),
            mpatches.Patch(color="#00d4ff", alpha=0.2,
                           label="Order Region (r=" + str(radius) + "km)"),
            mpatches.Patch(color="#ff9f43", alpha=0.2,
                           label="Shop Region (r=" + str(radius) + "km)"),
        ]
        ax.legend(handles=legend_items, loc="upper right",
                  facecolor="#161b22", edgecolor="#30363d",
                  labelcolor="white", fontsize=8, framealpha=0.9)
        plt.tight_layout()
        return fig
    except Exception as e:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor("#0d1117")
        ax.text(0.5, 0.5, "Drill map error: " + str(e), ha="center", va="center",
                transform=ax.transAxes, color="red")
        return fig


def compute_savings(dist_saved_km, riders_saved, n_riders_used, n_orders):
    fuel = dist_saved_km * 0.08
    co2 = fuel * 2.3
    cost = dist_saved_km * 4.5
    energy = fuel * 34.2
    return {
        "fuel_L": round(fuel, 2),
        "co2_kg": round(co2, 2),
        "cost_INR": round(cost, 2),
        "energy_MJ": round(energy, 2),
        "orders_per_rider": round(n_orders / max(1, n_riders_used), 2),
    }


def generate_map(city, n_orders, n_shops, n_riders):
    global _map_state
    try:
        n_orders = max(1, int(float(str(n_orders))))
        n_shops = max(1, min(int(float(str(n_shops))), n_orders))
        n_riders = max(1, int(float(str(n_riders))))

        orders_xy = generate_random_positions(n_orders, city)
        shops_xy = generate_random_positions(n_shops, city)
        riders_xy = generate_random_positions(n_riders, city)

        _map_state = {
            "orders": orders_xy, "shops": shops_xy, "riders": riders_xy,
            "city": city, "n_orders": n_orders, "n_shops": n_shops, "n_riders": n_riders,
        }

        fig = make_initial_map(orders_xy, shops_xy, riders_xy, city, n_orders, n_shops, n_riders)
        msg = ("Map generated for " + city + ": " + str(n_orders) + " orders, " +
               str(n_shops) + " shops, " + str(n_riders) + " riders.\n" +
               "Click 'Refresh' for a new layout or 'Confirm and Run Agent' to start.")
        return fig, msg
    except Exception as e:
        import traceback
        return None, "Map error: " + str(e) + "\n" + traceback.format_exc()[:600]


def run_agent(city, n_orders, n_shops, n_riders):
    import pandas as pd
    global _map_state

    try:
        n_orders = max(1, int(float(str(n_orders))))
        n_shops = max(1, min(int(float(str(n_shops))), n_orders))
        n_riders = max(1, int(float(str(n_riders))))

        if (not _map_state or _map_state.get("city") != city or
                _map_state.get("n_orders") != n_orders or
                _map_state.get("n_shops") != n_shops or
                _map_state.get("n_riders") != n_riders):
            generate_map(city, n_orders, n_shops, n_riders)

        orders_xy = _map_state["orders"]
        shops_xy = _map_state["shops"]
        riders_xy = _map_state["riders"]

        # Phase 1: absolute riders (hidden, 1km always)
        abs_riders, _, _, _, _ = compute_absolute_riders(orders_xy, shops_xy, radius=1.0)

        # Phase 2: difficulty + radius
        difficulty, radius = decide_difficulty(n_riders, abs_riders)

        # Phase 3: run drills
        drill_maps = []
        current_orders_xy = list(orders_xy)
        current_orders_indices = list(range(len(orders_xy)))
        current_riders_xy = list(riders_xy)
        all_delivered_global = []
        drill_num = 0
        total_dist_traveled = 0.0
        done = False
        or_regs = []
        sr_regs = []
        rider_asgn = {}

        while not done and drill_num < 10 and current_orders_xy:
            drill_num += 1
            delivered_local, undelivered_local, rider_asgn, idle_rids, or_regs, sr_regs = \
                run_delivery_drill(
                    current_orders_xy, shops_xy, current_riders_xy,
                    radius, {}
                )

            # Map local -> global
            delivered_global = [current_orders_indices[i] for i in delivered_local]
            all_delivered_global.extend(delivered_global)

            # Accumulate distance
            for r_idx, info in rider_asgn.items():
                if r_idx < len(current_riders_xy):
                    r_pos = current_riders_xy[r_idx]
                    for si in info.get("shops", []):
                        if si < len(shops_xy):
                            total_dist_traveled += euclidean_km(r_pos, shops_xy[si])
                    for oi in info.get("orders", []):
                        if oi < len(current_orders_xy) and info.get("shops"):
                            si = info["shops"][0]
                            if si < len(shops_xy):
                                total_dist_traveled += euclidean_km(
                                    shops_xy[si], current_orders_xy[oi])

            fig = make_drill_map(
                current_orders_xy, shops_xy, current_riders_xy,
                city, drill_num,
                delivered_local, undelivered_local, rider_asgn, idle_rids,
                or_regs, sr_regs, radius, difficulty, len(current_orders_xy),
            )
            drill_maps.append(fig)
            plt.close("all")

            if not undelivered_local:
                done = True
                break

            # Drill setup: delivered order positions -> new riders
            new_riders_xy = [current_orders_xy[i] for i in delivered_local]
            current_orders_xy = [current_orders_xy[i] for i in undelivered_local]
            current_orders_indices = [current_orders_indices[i] for i in undelivered_local]
            current_riders_xy = new_riders_xy

            if not current_orders_xy:
                done = True

        n_delivered = len(all_delivered_global)
        all_undelivered = [i for i in range(n_orders) if i not in all_delivered_global]
        accuracy = round(n_delivered / max(n_orders, 1) * 100.0, 1)

        riders_used = len(rider_asgn)
        riders_saved = max(0, n_riders - riders_used)

        delivery_score = n_delivered / max(n_orders, 1)
        efficiency_score = riders_saved / max(n_riders, 1)
        drill_factor = max(0.0, 1.0 - (drill_num - 1) * 0.05)
        episode_score = round(delivery_score * 0.60 + efficiency_score * 0.20 + drill_factor * 0.20, 4)

        W, H = _get_bounds(city)
        city_diag = math.sqrt(W ** 2 + H ** 2)
        baseline_dist = n_riders * city_diag * 0.5
        dist_saved = max(0.0, baseline_dist - total_dist_traveled)
        sav = compute_savings(dist_saved, riders_saved, riders_used, n_delivered)

        stats_rows = [
            ["Difficulty", DIFFICULTY_LABELS.get(difficulty, difficulty)],
            ["City", city],
            ["Orders Total", str(n_orders)],
            ["Orders Delivered", str(n_delivered)],
            ["Accuracy", str(accuracy) + "%"],
            ["Riders Input", str(n_riders)],
            ["Riders Used", str(riders_used)],
            ["Riders Saved", str(riders_saved)],
            ["Absolute Min Riders Needed", str(abs_riders)],
            ["Order Regions Formed", str(len(or_regs))],
            ["Shop Regions Formed", str(len(sr_regs))],
            ["Region Radius Used", str(radius) + " km"],
            ["Number of Drills", str(drill_num)],
            ["Reward Score", str(episode_score) + " / 1.0"],
            ["", ""],
            ["--- SAVINGS ---", "---"],
            ["Fuel Saved (liters)", str(sav["fuel_L"])],
            ["CO2 Saved (kg)", str(sav["co2_kg"])],
            ["Cost Saved (INR)", str(sav["cost_INR"])],
            ["Energy Saved (MJ)", str(sav["energy_MJ"])],
            ["Orders per Active Rider", str(sav["orders_per_rider"])],
            ["Total Distance Traveled (km)", str(round(total_dist_traveled, 2))],
        ]

        maps = (drill_maps + [None] * 5)[:5]
        status = ("Agent done: " + str(drill_num) + " drill(s). " +
                  "Reward Score: " + str(episode_score) + " | " +
                  "Accuracy: " + str(accuracy) + "% | " +
                  "Difficulty: " + difficulty.upper() + " | " +
                  "Fuel saved: " + str(sav["fuel_L"]) + "L")

        return (
            pd.DataFrame(stats_rows, columns=["Metric", "Value"]),
            maps[0], maps[1], maps[2], maps[3], maps[4],
            status,
        )

    except Exception as e:
        import traceback
        import pandas as pd
        tb = traceback.format_exc()
        return (
            pd.DataFrame([["Error", str(e)[:300]], ["Trace", tb[:500]]],
                         columns=["Metric", "Value"]),
            None, None, None, None, None,
            "Agent error: " + str(e),
        )


# ---- Gradio UI ----
with gr.Blocks(title="AgentDeli") as demo:
    gr.Markdown(
        "# AgentDeli - Adaptive Delivery Routing AI Agent\n"
        "*Real-world last-mile delivery routing AI on actual Indian city grids.*"
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            gr.Markdown("### Select City")
            city_radio = gr.Radio(choices=CITY_LIST, value="Indore", label="City")
            gr.Markdown("### Input Parameters")
            n_orders_input = gr.Number(value=10, label="Number of Orders (1-500)",
                                       precision=0, minimum=1, maximum=500)
            n_shops_input = gr.Number(value=5, label="Number of Shops (max = orders)",
                                      precision=0, minimum=1, maximum=500)
            n_riders_input = gr.Number(value=6, label="Number of Riders (min 1)",
                                       precision=0, minimum=1, maximum=500)
            with gr.Row():
                gen_btn = gr.Button("Generate / Refresh Map", variant="secondary", size="lg")
                run_btn = gr.Button("Confirm and Run Agent", variant="primary", size="lg")
            status_box = gr.Textbox(
                label="Status",
                interactive=False,
                value="Select city and inputs, then click Generate Map.",
                lines=5,
            )
        with gr.Column(scale=3):
            map_plot = gr.Plot(label="City Map")

    gr.Markdown("---")
    gr.Markdown("## Episode Results")
    stats_table = gr.Dataframe(
        label="Stats and Savings",
        headers=["Metric", "Value"],
        interactive=False,
        wrap=True,
    )
    gr.Markdown("## Delivery Maps (one per drill)")
    with gr.Row():
        drill1 = gr.Plot(label="Drill 1")
        drill2 = gr.Plot(label="Drill 2")
    with gr.Row():
        drill3 = gr.Plot(label="Drill 3")
        drill4 = gr.Plot(label="Drill 4")
    drill5 = gr.Plot(label="Drill 5+")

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
    demo.load(
        fn=generate_map,
        inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
        outputs=[map_plot, status_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)