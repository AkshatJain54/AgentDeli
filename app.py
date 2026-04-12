import os
import sys
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_env_ok = False
_import_err_msg = ""

try:
    from delivery_env.generator import (
        get_city_km_bounds, generate_random_positions, euclidean_km,
        build_circular_regions, compute_absolute_riders, decide_difficulty,
        run_delivery_drill
    )
    _env_ok = True
except Exception as _e:
    import traceback
    _import_err_msg = traceback.format_exc()
    # Fallback implementations
    import random

    def get_city_km_bounds(city):
        defaults = {"Indore":(27.7,24.7),"Mumbai":(49.7,49.7),"Delhi":(55.5,55.5),
                    "Bengaluru":(33.3,33.3),"Chennai":(22.2,33.3),"Hyderabad":(27.7,27.7),"Kolkata":(27.7,27.7)}
        w, h = defaults.get(city, (30.0, 30.0))
        return {"width": w, "height": h}

    def generate_random_positions(n, city):
        b = get_city_km_bounds(city)
        W, H = b["width"], b["height"]
        return [(round(random.uniform(0.5, W-0.5), 3), round(random.uniform(0.5, H-0.5), 3)) for _ in range(n)]

    def euclidean_km(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

    def build_circular_regions(positions, radius):
        return [{"id": f"r{i}", "cx": p[0], "cy": p[1], "radius": radius,
                 "members": [i], "internal_dist": 0.0} for i, p in enumerate(positions)]

    def compute_absolute_riders(order_positions, shop_positions, radius=1.0):
        n = min(len(order_positions), len(shop_positions))
        order_regions = build_circular_regions(order_positions, radius)
        shop_regions = build_circular_regions(shop_positions, radius)
        matched = list(zip(shop_regions[:n], order_regions[:n]))
        isolated = shop_regions[n:]
        return n, order_regions, shop_regions, matched, isolated

    def decide_difficulty(n_riders, absolute_riders):
        if absolute_riders == 0: return "easy", 1.0
        r = n_riders / absolute_riders
        if r >= 1.0: return "easy", 1.0
        elif r >= 0.45: return "medium", 1.5
        elif r >= 0.20: return "hard", 2.0
        else: return "super_hard", 2.5

    def run_delivery_drill(order_positions, shop_positions, rider_positions, radius, order_to_shop_map):
        delivered = list(range(min(len(rider_positions), len(order_positions))))
        undelivered = list(range(len(delivered), len(order_positions)))
        assignments = {i: {"shops": [i % max(1,len(shop_positions))], "orders": [i], "dist": 1.0}
                      for i in range(len(delivered))}
        idle = list(range(len(delivered), len(rider_positions)))
        or_regs = build_circular_regions(order_positions, radius)
        sr_regs = build_circular_regions(shop_positions, radius)
        return delivered, undelivered, assignments, idle, or_regs, sr_regs

import gradio as gr

CITY_LIST = ["Indore", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata"]

DIFFICULTY_COLORS = {
    "easy": "#00ff88",
    "medium": "#ffdd00",
    "hard": "#ff8800",
    "super_hard": "#ff2244"
}

DIFFICULTY_LABELS = {
    "easy": "EASY (radius 1km)",
    "medium": "MEDIUM (radius 1.5km)",
    "hard": "HARD (radius 2km)",
    "super_hard": "SUPER HARD (radius 2.5km)"
}

_map_state = {}

# Fuel/energy constants
FUEL_PER_KM = 0.08   # liters per km (average bike)
CO2_PER_LITER = 2.3  # kg CO2 per liter
COST_PER_KM = 4.5    # INR per km
AVG_RIDER_DAILY_KM = 80  # baseline km if no optimization


def _get_bounds(city):
    try:
        b = get_city_km_bounds(city)
        return b["width"], b["height"]
    except:
        return 30.0, 30.0


def make_initial_map(orders_xy, shops_xy, riders_xy, city, n_orders, n_shops, n_riders):
    try:
        W, H = _get_bounds(city)
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor("#0d1117")
        ax.set_xlim(-1, W + 1)
        ax.set_ylim(-1, H + 1)
        ax.set_xlabel("km (East → West)", color="#8b949e", fontsize=10)
        ax.set_ylabel("km (South → North)", color="#8b949e", fontsize=10)
        ax.tick_params(colors="#8b949e")
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")
        ax.grid(True, alpha=0.1, color="#8b949e", linestyle="--")
        ax.set_title(f"{city} — {n_orders} Orders | {n_shops} Shops | {n_riders} Riders",
                    color="white", fontsize=15, fontweight="bold", pad=15)

        # City border
        rect = plt.Rectangle((0, 0), W, H, fill=False, edgecolor="#ff6b6b",
                             linewidth=2.5, linestyle="--", zorder=2)
        ax.add_patch(rect)

        # Orders - cyan circles
        for i, (x, y) in enumerate(orders_xy):
            ax.scatter(x, y, c="#00d4ff", s=200, zorder=6, edgecolors="white",
                      linewidths=1.5, marker="o", alpha=0.9)
            ax.annotate(f"O{i+1}", (x, y), xytext=(5, 5), textcoords="offset points",
                       color="#00d4ff", fontsize=7, fontweight="bold",
                       path_effects=[pe.withStroke(linewidth=2, foreground='black')])

        # Shops - orange squares
        for i, (x, y) in enumerate(shops_xy):
            ax.scatter(x, y, c="#ff9f43", s=250, zorder=6, edgecolors="white",
                      linewidths=1.5, marker="s", alpha=0.9)
            ax.annotate(f"S{i+1}", (x, y), xytext=(5, 5), textcoords="offset points",
                       color="#ff9f43", fontsize=7, fontweight="bold",
                       path_effects=[pe.withStroke(linewidth=2, foreground='black')])

        # Riders - green stars
        for i, (x, y) in enumerate(riders_xy):
            ax.scatter(x, y, c="#55efc4", s=280, zorder=6, edgecolors="white",
                      linewidths=1.2, marker="*", alpha=0.9)
            ax.annotate(f"R{i+1}", (x, y), xytext=(5, 5), textcoords="offset points",
                       color="#55efc4", fontsize=7, fontweight="bold",
                       path_effects=[pe.withStroke(linewidth=2, foreground='black')])

        legend_items = [
            mpatches.Patch(color="#00d4ff", label=f"Order Address ({n_orders})"),
            mpatches.Patch(color="#ff9f43", label=f"Shop ({n_shops})"),
            mpatches.Patch(color="#55efc4", label=f"Rider ({n_riders})"),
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
        ax.text(0.5, 0.5, f"Map error: {e}", ha="center", va="center",
               transform=ax.transAxes, color="red", fontsize=10)
        return fig


def make_drill_map(orders_xy, shops_xy, riders_xy, city, drill_num,
                   delivered_ids, undelivered_ids, rider_assignments,
                   idle_rider_ids, or_regions, sr_regions, radius,
                   difficulty, total_orders):
    try:
        W, H = _get_bounds(city)
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor("#0d1117")
        ax.set_xlim(-1, W + 1)
        ax.set_ylim(-1, H + 1)
        ax.set_xlabel("km (East → West)", color="#8b949e", fontsize=10)
        ax.set_ylabel("km (South → North)", color="#8b949e", fontsize=10)
        ax.tick_params(colors="#8b949e")
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")
        ax.grid(True, alpha=0.1, color="#8b949e", linestyle="--")

        diff_color = DIFFICULTY_COLORS.get(difficulty, "#ffffff")
        n_del = len(delivered_ids)
        ax.set_title(
            f"{city} — Drill {drill_num} | {DIFFICULTY_LABELS.get(difficulty, difficulty)} | "
            f"{n_del}/{total_orders} Delivered",
            color=diff_color, fontsize=13, fontweight="bold", pad=15
        )

        rect = plt.Rectangle((0, 0), W, H, fill=False, edgecolor="#ff6b6b",
                             linewidth=2.5, linestyle="--", zorder=2)
        ax.add_patch(rect)

        # Draw ORDER REGIONS - cyan dashed circles
        for r in (or_regions or []):
            try:
                c = plt.Circle((r["cx"], r["cy"]), r["radius"],
                               fill=True, facecolor="#00d4ff", alpha=0.06,
                               edgecolor="#00d4ff", linewidth=2, linestyle="--", zorder=3)
                ax.add_patch(c)
                ax.annotate(f"OR({len(r['members'])})", (r["cx"], r["cy"]),
                           ha="center", va="center", color="#00d4ff",
                           fontsize=6, alpha=0.7)
            except:
                pass

        # Draw SHOP REGIONS - orange dashed circles
        for r in (sr_regions or []):
            try:
                c = plt.Circle((r["cx"], r["cy"]), r["radius"],
                               fill=True, facecolor="#ff9f43", alpha=0.06,
                               edgecolor="#ff9f43", linewidth=2, linestyle=":", zorder=3)
                ax.add_patch(c)
            except:
                pass

        # Draw delivery connections: Rider -> Shop -> Order
        RIDER_COLORS = [
            "#ffd700", "#ff6b81", "#7bed9f", "#70a1ff", "#eccc68",
            "#ff4757", "#2ed573", "#a29bfe", "#fd79a8", "#00cec9",
            "#e17055", "#74b9ff", "#55efc4", "#fdcb6e", "#6c5ce7"
        ]

        for rider_idx, info in (rider_assignments or {}).items():
            color = RIDER_COLORS[rider_idx % len(RIDER_COLORS)]
            r_xy = riders_xy[rider_idx] if rider_idx < len(riders_xy) else None
            if r_xy is None:
                continue

            for shop_idx in info.get("shops", []):
                if shop_idx < len(shops_xy):
                    s_xy = shops_xy[shop_idx]
                    # Rider to Shop: thick solid line
                    ax.annotate("", xy=s_xy, xytext=r_xy,
                               arrowprops=dict(arrowstyle="-|>", color=color,
                                             lw=2.5, mutation_scale=15))

                    for order_idx in info.get("orders", []):
                        if order_idx < len(orders_xy):
                            o_xy = orders_xy[order_idx]
                            # Shop to Order: dashed line
                            ax.plot([s_xy[0], o_xy[0]], [s_xy[1], o_xy[1]],
                                   color=color, linewidth=1.8, alpha=0.85,
                                   linestyle="--", zorder=4)

        # Plot Orders
        for i, (x, y) in enumerate(orders_xy):
            if i in (undelivered_ids or []):
                color = "#ff4757"
                marker = "X"
                size = 220
            else:
                color = "#00d4ff"
                marker = "o"
                size = 180
            ax.scatter(x, y, c=color, s=size, zorder=7,
                      edgecolors="white", linewidths=1.5, marker=marker, alpha=0.95)
            ax.annotate(f"O{i+1}", (x, y), xytext=(5, 5), textcoords="offset points",
                       color=color, fontsize=7, fontweight="bold",
                       path_effects=[pe.withStroke(linewidth=2, foreground='black')])

        # Plot Shops
        for i, (x, y) in enumerate(shops_xy):
            ax.scatter(x, y, c="#ff9f43", s=250, zorder=7,
                      edgecolors="white", linewidths=1.5, marker="s", alpha=0.95)
            ax.annotate(f"S{i+1}", (x, y), xytext=(5, 5), textcoords="offset points",
                       color="#ff9f43", fontsize=7, fontweight="bold",
                       path_effects=[pe.withStroke(linewidth=2, foreground='black')])

        # Plot Riders
        for i, (x, y) in enumerate(riders_xy):
            is_idle = i in (idle_rider_ids or [])
            color = "#636e72" if is_idle else RIDER_COLORS[i % len(RIDER_COLORS)]
            marker = "X" if is_idle else "*"
            ax.scatter(x, y, c=color, s=300, zorder=7,
                      edgecolors="white", linewidths=1.2, marker=marker, alpha=0.95)
            label = f"R{i+1}(idle)" if is_idle else f"R{i+1}"
            ax.annotate(label, (x, y), xytext=(5, 5), textcoords="offset points",
                       color=color, fontsize=7, fontweight="bold",
                       path_effects=[pe.withStroke(linewidth=2, foreground='black')])

        legend_items = [
            mpatches.Patch(color="#00d4ff", label="Order (delivered)"),
            mpatches.Patch(color="#ff4757", label="Order (undelivered)"),
            mpatches.Patch(color="#ff9f43", label="Shop"),
            mpatches.Patch(color="#55efc4", label="Rider (active)"),
            mpatches.Patch(color="#636e72", label="Rider (idle)"),
            mpatches.Patch(color="#00d4ff", alpha=0.15, label=f"Order Region (r={radius}km)"),
            mpatches.Patch(color="#ff9f43", alpha=0.15, label=f"Shop Region (r={radius}km)"),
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
        ax.text(0.5, 0.5, f"Map error: {e}", ha="center", va="center",
               transform=ax.transAxes, color="red")
        return fig


def compute_savings(total_distance_saved_km, riders_saved, n_riders_used, n_orders):
    fuel_saved = total_distance_saved_km * 0.08
    co2_saved = fuel_saved * 2.3
    cost_saved = total_distance_saved_km * 4.5
    energy_saved = fuel_saved * 34.2  # MJ per liter petrol
    return {
        "fuel_saved_L": round(fuel_saved, 2),
        "co2_saved_kg": round(co2_saved, 2),
        "cost_saved_INR": round(cost_saved, 2),
        "energy_saved_MJ": round(energy_saved, 2),
        "riders_saved": riders_saved,
        "orders_per_rider": round(n_orders / max(1, n_riders_used), 2)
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
        msg = (f"Map generated for {city}: {n_orders} orders, {n_shops} shops, {n_riders} riders.\n"
               f"Click 'Refresh' for new layout or 'Confirm and Run Agent' to start delivery.")
        return fig, msg
    except Exception as e:
        import traceback
        return None, f"Map error: {e}\n{traceback.format_exc()[:500]}"


def run_agent(city, n_orders, n_shops, n_riders):
    import pandas as pd
    global _map_state

    try:
        n_orders = max(1, int(float(str(n_orders))))
        n_shops = max(1, min(int(float(str(n_shops))), n_orders))
        n_riders = max(1, int(float(str(n_riders))))

        if (not _map_state or _map_state.get("city") != city or
                _map_state.get("n_orders") != n_orders):
            generate_map(city, n_orders, n_shops, n_riders)

        orders_xy = _map_state["orders"]
        shops_xy = _map_state["shops"]
        riders_xy = _map_state["riders"]

        # STEP 1: Compute absolute riders (hidden, always 1km)
        abs_riders, _, _, _, _ = compute_absolute_riders(orders_xy, shops_xy, radius=1.0)

        # STEP 2: Decide difficulty
        difficulty, radius = decide_difficulty(n_riders, abs_riders)

        # STEP 3: Run drills
        drill_maps = []
        current_orders_xy = list(orders_xy)
        current_orders_indices = list(range(len(orders_xy)))
        current_riders_xy = list(riders_xy)
        all_delivered = []
        all_undelivered = list(range(len(orders_xy)))
        drill_num = 0
        total_dist_traveled = 0.0
        done = False

        while not done and drill_num < 10 and current_orders_xy:
            drill_num += 1
            delivered_local, undelivered_local, rider_asgn, idle_rids, or_regs, sr_regs = \
                run_delivery_drill(
                    current_orders_xy, shops_xy, current_riders_xy,
                    radius, {}
                )

            # Map local indices back to global indices
            delivered_global = [current_orders_indices[i] for i in delivered_local]
            undelivered_global = [current_orders_indices[i] for i in undelivered_local]
            all_delivered.extend(delivered_global)

            # Compute distances for this drill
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
                                total_dist_traveled += euclidean_km(shops_xy[si], current_orders_xy[oi])

            fig = make_drill_map(
                current_orders_xy, shops_xy, current_riders_xy, city, drill_num,
                delivered_local, undelivered_local, rider_asgn, idle_rids,
                or_regs, sr_regs, radius, difficulty, len(current_orders_xy)
            )
            drill_maps.append(fig)
            plt.close("all")

            if not undelivered_local:
                done = True
                break

            # DRILL LOGIC: delivered order addresses become new rider positions
            new_rider_positions = [current_orders_xy[i] for i in delivered_local]
            current_orders_xy = [current_orders_xy[i] for i in undelivered_local]
            current_orders_indices = [current_orders_indices[i] for i in undelivered_local]
            current_riders_xy = new_rider_positions

            if not current_orders_xy:
                done = True

        all_undelivered = [i for i in range(n_orders) if i not in all_delivered]
        n_delivered = len(all_delivered)
        accuracy = round(n_delivered / n_orders * 100, 1)

        # Riders actually used vs saved
        riders_used = min(n_riders, len(rider_asgn) if 'rider_asgn' in dir() else n_riders)
        riders_saved = n_riders - riders_used

        # Episode score
        delivery_score = n_delivered / n_orders
        efficiency_score = riders_saved / max(1, n_riders)
        drill_penalty = max(0, 1 - (drill_num - 1) * 0.05)
        episode_score = round(delivery_score * 0.6 + efficiency_score * 0.2 + drill_penalty * 0.2, 4)

        # Savings computation
        # Baseline: if each rider traveled independently avg_city_km
        W, H = _get_bounds(city)
        city_diagonal = math.sqrt(W**2 + H**2)
        baseline_dist = n_riders * city_diagonal * 0.5
        dist_saved = max(0, baseline_dist - total_dist_traveled)
        savings = compute_savings(dist_saved, riders_saved, riders_used, n_orders)

        # Build stats table
        stats_rows = [
            ["🎯 Difficulty", DIFFICULTY_LABELS.get(difficulty, difficulty)],
            ["🏙️ City", city],
            ["📦 Orders Total", n_orders],
            ["✅ Orders Delivered", n_delivered],
            ["📊 Accuracy", f"{accuracy}%"],
            ["🛵 Riders Input", n_riders],
            ["🛵 Riders Used", riders_used],
            ["💾 Riders Saved", riders_saved],
            ["⚡ Absolute Min Riders", abs_riders],
            ["📍 Order Regions Formed", len(or_regs) if 'or_regs' in dir() else "?"],
            ["🏪 Shop Regions Formed", len(sr_regs) if 'sr_regs' in dir() else "?"],
            ["📏 Region Radius Used", f"{radius} km"],
            ["🔄 Number of Drills", drill_num],
            ["🏆 Episode Score", f"{episode_score} / 1.0"],
            ["", ""],
            ["⛽ Fuel Saved", f"{savings['fuel_saved_L']} liters"],
            ["🌿 CO₂ Saved", f"{savings['co2_saved_kg']} kg"],
            ["💰 Cost Saved (est.)", f"₹{savings['cost_saved_INR']}"],
            ["⚡ Energy Saved", f"{savings['energy_saved_MJ']} MJ"],
            ["📦 Orders per Active Rider", savings['orders_per_rider']],
            ["🚀 Total Distance Traveled", f"{round(total_dist_traveled, 2)} km"],
        ]

        maps = (drill_maps + [None] * 5)[:5]
        status = (f"✅ Agent completed {drill_num} drill(s). "
                 f"Score: {episode_score} | Accuracy: {accuracy}% | "
                 f"Difficulty: {difficulty.upper()} | Fuel saved: {savings['fuel_saved_L']}L")

        return (pd.DataFrame(stats_rows, columns=["Metric", "Value"]),
                maps[0], maps[1], maps[2], maps[3], maps[4], status)

    except Exception as e:
        import traceback
        err = traceback.format_exc()
        import pandas as pd
        return (pd.DataFrame([["Error", str(e)[:300]], ["Trace", err[:400]]],
                             columns=["Metric", "Value"]),
                None, None, None, None, None, f"Agent error: {e}")


# ---- GRADIO UI ----
with gr.Blocks(
    title="AgentDeli",
    css="""
    .gradio-container { background: #0d1117 !important; }
    .gr-button-primary { background: #ff9f43 !important; border-color: #ff9f43 !important; }
    .gr-button-secondary { background: #30363d !important; border-color: #30363d !important; color: white !important; }
    footer { display: none !important; }
    """
) as demo:
    gr.Markdown("""
    # 🚚 AgentDeli — Adaptive Delivery Routing AI Agent
    *Real-world last-mile delivery routing on actual Indian city grids. Agent learns difficulty from experience.*
    """)

    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            gr.Markdown("### 🏙️ Select City")
            city_radio = gr.Radio(choices=CITY_LIST, value="Indore", label="City")
            gr.Markdown("### 📊 Input Parameters")
            n_orders_input = gr.Number(value=10, label="Number of Orders (1-500)", precision=0, minimum=1, maximum=500)
            n_shops_input = gr.Number(value=5, label="Number of Shops (max = orders)", precision=0, minimum=1, maximum=500)
            n_riders_input = gr.Number(value=6, label="Number of Riders (min 1)", precision=0, minimum=1, maximum=500)
            with gr.Row():
                gen_btn = gr.Button("🔄 Generate / Refresh Map", variant="secondary", size="lg")
                run_btn = gr.Button("▶️ Confirm and Run Agent", variant="primary", size="lg")
            status_box = gr.Textbox(
                label="📡 Status",
                interactive=False,
                value="Select city and inputs, then click Generate Map.",
                lines=5
            )
            if not _env_ok:
                gr.Markdown(f"⚠️ **Running in fallback mode.** Error: `{_import_err_msg[:200]}`")

        with gr.Column(scale=3):
            map_plot = gr.Plot(label="🗺️ City Map")

    gr.Markdown("---")
    gr.Markdown("## 📈 Episode Results")
    stats_table = gr.Dataframe(
        label="Stats & Savings",
        headers=["Metric", "Value"],
        interactive=False,
        wrap=True
    )
    gr.Markdown("## 🗺️ Delivery Maps (one per drill)")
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