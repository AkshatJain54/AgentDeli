
# ---- standard imports ----
import os
import sys
import math
import random
import json
from typing import Dict, List, Tuple, Any

import pandas as pd
import folium
from folium import plugins
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from delivery_env.generator import (
    euclidean_km,
    build_circular_regions,
    compute_absolute_riders,
    decide_difficulty,
    run_delivery_drill,
)

# ---- City Metadata ----
CITY_DATA = {
    "Indore": {"center": (22.7196, 75.8577), "bbox_km": (30, 25)},
    "Mumbai": {"center": (19.0760, 72.8777), "bbox_km": (45, 30)},
    "Delhi": {"center": (28.6139, 77.2090), "bbox_km": (50, 40)},
    "Bengaluru": {"center": (12.9716, 77.5946), "bbox_km": (40, 35)},
    "Chennai": {"center": (13.0827, 80.2707), "bbox_km": (35, 30)},
    "Hyderabad": {"center": (17.3850, 78.4867), "bbox_km": (40, 35)},
    "Kolkata": {"center": (22.5726, 88.3639), "bbox_km": (35, 30)},
}

CITY_LIST = list(CITY_DATA.keys())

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

# ---- Helper Functions ----

def latlon_to_km(lat, lon, center_lat, center_lon):
    """Simple projection: GPS -> KM (relative to city center)"""
    y = (lat - center_lat) * 110.574
    x = (lon - center_lon) * 111.320 * math.cos(math.radians(center_lat))
    return x, y

def km_to_latlon(x, y, center_lat, center_lon):
    """Simple projection: KM -> GPS (relative to city center)"""
    lat = center_lat + (y / 110.574)
    lon = center_lon + (x / (111.320 * math.cos(math.radians(center_lat))))
    return lat, lon

def generate_gps_positions(n, city):
    cfg = CITY_DATA[city]
    center_lat, center_lon = cfg["center"]
    w_km, h_km = cfg["bbox_km"]
    
    positions = []
    for _ in range(n):
        # random offset in KM within bbox
        dx = random.uniform(-w_km/2, w_km/2)
        dy = random.uniform(-h_km/2, h_km/2)
        lat, lon = km_to_latlon(dx, dy, center_lat, center_lon)
        positions.append((lat, lon))
    return positions

def get_map_html(m):
    return m.get_root().render()

# ---- Map Rendering ----

def make_initial_map(city, orders_gps, shops_gps, riders_gps):
    cfg = CITY_DATA[city]
    m = folium.Map(location=cfg["center"], zoom_start=12, tiles="OpenStreetMap")
    
    for i, (lat, lon) in enumerate(orders_gps):
        folium.CircleMarker(
            location=[lat, lon],
            radius=6,
            popup=f"Order O{i+1}",
            color="#00d4ff",
            fill=True,
            fill_color="#00d4ff",
            fill_opacity=0.7
        ).add_to(m)
        
    for i, (lat, lon) in enumerate(shops_gps):
        folium.Marker(
            location=[lat, lon],
            popup=f"Shop S{i+1}",
            icon=folium.Icon(color="orange", icon="square", prefix="fa")
        ).add_to(m)
        
    for i, (lat, lon) in enumerate(riders_gps):
        folium.Marker(
            location=[lat, lon],
            popup=f"Rider R{i+1}",
            icon=folium.Icon(color="green", icon="star", prefix="fa")
        ).add_to(m)
        
    return get_map_html(m)

def make_drill_map(city, drill_num, orders_gps, shops_gps, riders_gps,
                   delivered_local, undelivered_local, rider_asgn,
                   idle_rids, or_regions, sr_regions, radius_km,
                   difficulty, n_total_orders):
    cfg = CITY_DATA[city]
    m = folium.Map(location=cfg["center"], zoom_start=12, tiles="OpenStreetMap")
    
    center_lat, center_lon = cfg["center"]
    
    # Draw Order Regions
    for r in (or_regions or []):
        lat, lon = km_to_latlon(r["cx"], r["cy"], center_lat, center_lon)
        folium.Circle(
            location=[lat, lon],
            radius=radius_km * 1000,
            color="#00d4ff",
            fill=True,
            fill_opacity=0.1,
            dash_array='5, 5',
            popup=f"Order Region: {len(r['members'])} orders"
        ).add_to(m)

    # Draw Shop Regions
    for r in (sr_regions or []):
        lat, lon = km_to_latlon(r["cx"], r["cy"], center_lat, center_lon)
        folium.Circle(
            location=[lat, lon],
            radius=radius_km * 1000,
            color="#ff9f43",
            fill=True,
            fill_opacity=0.1,
            dash_array='2, 2',
            popup=f"Shop Region: {len(r['members'])} shops"
        ).add_to(m)

    # Connections
    for rider_idx, info in (rider_asgn or {}).items():
        color = RIDER_COLORS[rider_idx % len(RIDER_COLORS)]
        if rider_idx >= len(riders_gps): continue
        r_gps = riders_gps[rider_idx]
        
        for shop_idx in info.get("shops", []):
            if shop_idx < len(shops_gps):
                s_gps = shops_gps[shop_idx]
                folium.PolyLine([r_gps, s_gps], color=color, weight=4, opacity=0.8).add_to(m)
                
                for order_idx in info.get("orders", []):
                    if order_idx < len(orders_gps):
                        o_gps = orders_gps[order_idx]
                        folium.PolyLine([s_gps, o_gps], color=color, weight=2, opacity=0.6, dash_array='10, 5').add_to(m)

    # Markers
    for i, (lat, lon) in enumerate(orders_gps):
        color = "#ff4757" if i in (undelivered_local or []) else "#00d4ff"
        folium.CircleMarker(
            location=[lat, lon],
            radius=7,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=f"Order O{i+1} {'(Undelivered)' if color=='#ff4757' else '(Delivered)'}"
        ).add_to(m)
        
    for i, (lat, lon) in enumerate(shops_gps):
        folium.Marker(
            location=[lat, lon],
            icon=folium.Icon(color="orange", icon="square", prefix="fa"),
            popup=f"Shop S{i+1}"
        ).add_to(m)
        
    for i, (lat, lon) in enumerate(riders_gps):
        is_idle = i in (idle_rids or [])
        icon_color = "lightgray" if is_idle else "green"
        folium.Marker(
            location=[lat, lon],
            icon=folium.Icon(color=icon_color, icon="star", prefix="fa"),
            popup=f"Rider R{i+1} {'(Idle)' if is_idle else '(Active)'}"
        ).add_to(m)
        
    return get_map_html(m)

# ---- Simulation Logic ----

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

        orders_gps = generate_gps_positions(n_orders, city)
        shops_gps = generate_gps_positions(n_shops, city)
        riders_gps = generate_gps_positions(n_riders, city)

        _map_state = {
            "orders": orders_gps, "shops": shops_gps, "riders": riders_gps,
            "city": city, "n_orders": n_orders, "n_shops": n_shops, "n_riders": n_riders,
        }

        html = make_initial_map(city, orders_gps, shops_gps, riders_gps)
        msg = (f"Map generated for {city}: {n_orders} orders, {n_shops} shops, {n_riders} riders.\n"
               "Positions are real GPS coordinates. Click 'Confirm and Run Agent' to start.")
        return html, msg
    except Exception as e:
        import traceback
        return f"<div>Error generating map: {str(e)}</div>", f"Error: {traceback.format_exc()}"

def run_agent(city, n_orders, n_shops, n_riders):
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

        orders_gps = _map_state["orders"]
        shops_gps = _map_state["shops"]
        riders_gps = _map_state["riders"]
        
        center_lat, center_lon = CITY_DATA[city]["center"]
        
        # Convert GPS to KM for original generator logic
        orders_km = [latlon_to_km(lat, lon, center_lat, center_lon) for lat, lon in orders_gps]
        shops_km = [latlon_to_km(lat, lon, center_lat, center_lon) for lat, lon in shops_gps]
        riders_km = [latlon_to_km(lat, lon, center_lat, center_lon) for lat, lon in riders_gps]

        # Phase 1: absolute riders
        abs_riders, _, _, _, _ = compute_absolute_riders(orders_km, shops_km, radius=1.0)

        # Phase 2: difficulty + radius
        difficulty, radius = decide_difficulty(n_riders, abs_riders)

        # Phase 3: run drills
        drill_htmls = []
        current_orders_km = list(orders_km)
        current_orders_indices = list(range(len(orders_km)))
        current_riders_km = list(riders_km)
        
        all_delivered_global = []
        drill_num = 0
        total_dist_traveled = 0.0
        done = False

        while not done and drill_num < 10 and current_orders_km:
            drill_num += 1
            delivered_local, undelivered_local, rider_asgn, idle_rids, or_regs, sr_regs = \
                run_delivery_drill(current_orders_km, shops_km, current_riders_km, radius, {})

            # Map local -> global
            delivered_global = [current_orders_indices[i] for i in delivered_local]
            all_delivered_global.extend(delivered_global)

            # Cumulative distance
            for r_idx, info in rider_asgn.items():
                if r_idx < len(current_riders_km):
                    r_pos = current_riders_km[r_idx]
                    for si in info.get("shops", []):
                        if si < len(shops_km):
                            total_dist_traveled += euclidean_km(r_pos, shops_km[si])
                    for oi in info.get("orders", []):
                        if oi < len(current_orders_km) and info.get("shops"):
                            si = info["shops"][0]
                            if si < len(shops_km):
                                total_dist_traveled += euclidean_km(shops_km[si], current_orders_km[oi])

            # GPS for rendering the drill map
            curr_riders_gps = [km_to_latlon(x, y, center_lat, center_lon) for x, y in current_riders_km]
            curr_orders_gps = [km_to_latlon(x, y, center_lat, center_lon) for x, y in current_orders_km]

            html = make_drill_map(
                city, drill_num,
                curr_orders_gps, shops_gps, curr_riders_gps,
                delivered_local, undelivered_local, rider_asgn, idle_rids,
                or_regs, sr_regs, radius, difficulty, len(current_orders_km)
            )
            drill_htmls.append(html)

            if not undelivered_local:
                done = True
                break

            # Next drill: delivered order positions -> new riders
            new_riders_km = [current_orders_km[i] for i in delivered_local]
            current_orders_km = [current_orders_km[i] for i in undelivered_local]
            current_orders_indices = [current_orders_indices[i] for i in undelivered_local]
            current_riders_km = new_riders_km

            if not current_orders_km: done = True

        n_delivered = len(all_delivered_global)
        accuracy = round(n_delivered / max(n_orders, 1) * 100.0, 1)
        riders_used = len(rider_asgn)
        riders_saved = max(0, n_riders - riders_used)
        
        # Scoring
        delivery_score = n_delivered / max(n_orders, 1)
        efficiency_score = riders_saved / max(n_riders, 1)
        drill_factor = max(0.0, 1.0 - (drill_num - 1) * 0.05)
        episode_score = round(delivery_score * 0.60 + efficiency_score * 0.20 + drill_factor * 0.20, 4)

        # Baseline comparison
        w_km, h_km = CITY_DATA[city]["bbox_km"]
        city_diag = math.sqrt(w_km**2 + h_km**2)
        baseline_dist = n_riders * city_diag * 0.5
        dist_saved = max(0.0, baseline_dist - total_dist_traveled)
        sav = compute_savings(dist_saved, riders_saved, riders_used, n_delivered)

        stats_rows = [
            ["Difficulty", DIFFICULTY_LABELS.get(difficulty, difficulty)],
            ["City", city],
            ["Orders Total", str(n_orders)],
            ["Orders Delivered", str(n_delivered)],
            ["Accuracy", f"{accuracy}%"],
            ["Riders Input", str(n_riders)],
            ["Riders Used", str(riders_used)],
            ["Riders Saved", str(riders_saved)],
            ["Absolute Min Riders Needed", str(abs_riders)],
            ["Region Radius Used", f"{radius} km"],
            ["Number of Drills", str(drill_num)],
            ["Reward Score", f"{episode_score} / 1.0"],
            ["--- SAVINGS ---", "---"],
            ["Fuel Saved (liters)", str(sav["fuel_L"])],
            ["CO2 Saved (kg)", str(sav["co2_kg"])],
            ["Cost Saved (INR)", str(sav["cost_INR"])],
            ["Total Distance Traveled (km)", str(round(total_dist_traveled, 2))],
        ]

        html_out = (drill_htmls + [""] * 5)[:5]
        status = (f"Agent task complete in {drill_num} drill(s). Score: {episode_score} | "
                  f"Accuracy: {accuracy}% | Fuel Saved: {sav['fuel_L']}L")

        return (
            pd.DataFrame(stats_rows, columns=["Metric", "Value"]),
            html_out[0], html_out[1], html_out[2], html_out[3], html_out[4],
            status,
        )

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        return (
            pd.DataFrame([["Error", str(e)]], columns=["Metric", "Value"]),
            f"<div>{str(e)}</div>", "", "", "", "", f"Error: {tb}"
        )

# ---- Gradio UI ----
with gr.Blocks(title="AgentDeli - Real Map") as demo:
    gr.Markdown("# AgentDeli - Interactive Last-Mile Delivery")
    
    with gr.Row():
        with gr.Column(scale=1):
            city_radio = gr.Radio(choices=CITY_LIST, value="Indore", label="City Selection")
            n_orders_input = gr.Slider(minimum=1, maximum=200, value=10, step=1, label="Orders")
            n_shops_input = gr.Slider(minimum=1, maximum=100, value=5, step=1, label="Shops")
            n_riders_input = gr.Slider(minimum=1, maximum=100, value=6, step=1, label="Riders")
            with gr.Row():
                gen_btn = gr.Button("Generate Location", variant="secondary")
                run_btn = gr.Button("Confirm & Run Simulation", variant="primary")
            status_box = gr.Textbox(label="Status", interactive=False)
        with gr.Column(scale=3):
            map_html = gr.HTML(label="Interactive City Map")

    gr.Markdown("---")
    stats_table = gr.Dataframe(label="Results & Environmental Impact")
    
    with gr.Row():
        d1 = gr.HTML(label="Drill 1")
        d2 = gr.HTML(label="Drill 2")
    with gr.Row():
        d3 = gr.HTML(label="Drill 3")
        d4 = gr.HTML(label="Drill 4")
    d5 = gr.HTML(label="Drill 5+")

    gen_btn.click(generate_map, [city_radio, n_orders_input, n_shops_input, n_riders_input], [map_html, status_box])
    run_btn.click(run_agent, [city_radio, n_orders_input, n_shops_input, n_riders_input], 
                  [stats_table, d1, d2, d3, d4, d5, status_box])
    
    demo.load(generate_map, [city_radio, n_orders_input, n_shops_input, n_riders_input], [map_html, status_box])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)