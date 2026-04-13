# app.py
import os
import sys
import math
import random
import html
import traceback
from typing import Dict, List, Tuple, Any

import pandas as pd
import folium
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from delivery_env.generator import (
    compute_absolute_riders,
    decide_difficulty,
    run_delivery_drill,
    reset_rewards,
    update_agent_memory,
    REWARD_LOG,
    AGENT_MEMORY
)
import delivery_env.generator as gen

# ---- Constants & Config ----
CITY_DATA = {
    "Indore":    {"center": (22.7196, 75.8577), "lat_range": (22.60, 22.84), "lon_range": (75.72, 75.99)},
    "Mumbai":    {"center": (19.0760, 72.8777), "lat_range": (18.89, 19.27), "lon_range": (72.77, 72.99)},
    "Delhi":     {"center": (28.6139, 77.2090), "lat_range": (28.40, 28.88), "lon_range": (76.84, 77.35)},
    "Bengaluru": {"center": (12.9716, 77.5946), "lat_range": (12.83, 13.14), "lon_range": (77.46, 77.75)},
    "Chennai":   {"center": (13.0827, 80.2707), "lat_range": (12.91, 13.23), "lon_range": (80.17, 80.33)},
    "Hyderabad": {"center": (17.3850, 78.4867), "lat_range": (17.25, 17.55), "lon_range": (78.35, 78.63)},
    "Kolkata":   {"center": (22.5726, 88.3639), "lat_range": (22.45, 22.70), "lon_range": (88.27, 88.47)},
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

def empty_drill_html(msg="No data for this drill"):
    return (f'<div style="background:#0d1117;min-height:400px;'
            f'display:flex;align-items:center;justify-content:center;'
            f'color:#555;font-size:16px;border-radius:8px;">'
            f'{msg}</div>')

_map_state = {}

# ---- Helper Functions ----
def haversine_km(p1, p2):
    try:
        if p1 == p2: return 0.0
        R = 6371
        lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
        lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
        return R * 2 * math.asin(math.sqrt(max(0.0, min(1.0, a))))
    except Exception:
        return 0.0

def latlon_to_km(lat, lon, lat_center, lon_center):
    x_km = (lon - lon_center) * 111.32 * math.cos(math.radians(lat_center))
    y_km = (lat - lat_center) * 110.574
    return x_km, y_km

def km_to_latlon(x_km, y_km, lat_center, lon_center):
    lon = lon_center + x_km / (111.32 * math.cos(math.radians(lat_center)))
    lat = lat_center + y_km / 110.574
    return lat, lon

def generate_gps_positions(n, city):
    cfg = CITY_DATA[city]
    min_lat, max_lat = cfg["lat_range"]
    min_lon, max_lon = cfg["lon_range"]
    
    positions = []
    for _ in range(n):
        lat = random.uniform(min_lat, max_lat)
        lon = random.uniform(min_lon, max_lon)
        positions.append((lat, lon))
    return positions

def get_map_html(m):
    map_html = m.get_root().render()
    escaped_html = html.escape(map_html)
    return f'<iframe srcdoc="{escaped_html}" width="100%" height="450px" style="border:none; border-radius: 8px;"></iframe>'

# ---- Map Rendering ----
def make_initial_map(city, orders_gps, shops_gps, riders_gps):
    cfg = CITY_DATA[city]
    m = folium.Map(location=cfg["center"], zoom_start=12, tiles="OpenStreetMap")
    
    for i, (lat, lon) in enumerate(orders_gps):
        folium.CircleMarker(
            location=[lat, lon],
            radius=8,
            color="blue",
            fill=True,
            fill_opacity=0.7,
            tooltip=f"O{i+1}"
        ).add_to(m)
        
    for i, (lat, lon) in enumerate(shops_gps):
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(
                html=f'<div style="width: 20px; height: 20px; background-color: orange; border: 2px solid darkorange; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: bold; color: white;">S{i+1}</div>',
                icon_anchor=(10, 10)
            ),
            tooltip=f"S{i+1}"
        ).add_to(m)
        
    for i, (lat, lon) in enumerate(riders_gps):
        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(
                html=f'<div style="width: 18px; height: 18px; border-radius: 50%; background-color: green; border: 2px solid darkgreen; display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: bold; color: white;">&#9733;</div>',
                icon_anchor=(9, 9)
            ),
            tooltip=f"R{i+1}"
        ).add_to(m)
        
    return get_map_html(m)

def make_absolute_map(city, abs_riders, n_orders, n_shops, orders_km, shops_km, o2s_map, or_regions, sr_regions, solo_orders, solo_shops, radius_km, center_lat, center_lon):
    try:
        cfg = CITY_DATA[city]
        m = folium.Map(location=cfg["center"], zoom_start=12, tiles="OpenStreetMap")
        radius_meters = 1000  # Always 1.0 km

        for i, (x, y) in enumerate(orders_km):
            lat, lon = km_to_latlon(x, y, center_lat, center_lon)
            folium.CircleMarker(
                location=[lat, lon], radius=8, color="blue", fill=True, fill_opacity=0.7, tooltip=f"O{i+1}"
            ).add_to(m)

        for i, (x, y) in enumerate(shops_km):
            lat, lon = km_to_latlon(x, y, center_lat, center_lon)
            folium.Marker(
                location=[lat, lon],
                icon=folium.DivIcon(
                    html=f'<div style="width: 20px; height: 20px; background-color: orange; border: 2px solid darkorange; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: bold; color: white;">S{i+1}</div>',
                    icon_anchor=(10, 10)
                ),
                tooltip=f"S{i+1}"
            ).add_to(m)

        order_region_map = {}
        for idx, r in enumerate(or_regions):
            members = r.get("members", [])
            for o in members:
                order_region_map[o] = idx
            if len(members) >= 2:
                lat, lon = km_to_latlon(r["cx"], r["cy"], center_lat, center_lon)
                folium.Circle(
                    location=[lat, lon], radius=radius_meters, color="#00d4ff",
                    fill=True, fill_opacity=0.08, dash_array="10", weight=2,
                    tooltip=f"Order Region: {len(members)} orders"
                ).add_to(m)

        for r in sr_regions:
            members = r.get("members", [])
            if len(members) >= 2:
                lat, lon = km_to_latlon(r["cx"], r["cy"], center_lat, center_lon)
                folium.Circle(
                    location=[lat, lon], radius=radius_meters, color="#ff9f43",
                    fill=True, fill_opacity=0.08, dash_array="10", weight=2,
                    tooltip=f"Shop Region: {len(members)} shops"
                ).add_to(m)
                
                orders_served = set()
                for s in members:
                    orders_served.update([o for o, shp in o2s_map.items() if shp == s])
                    
                regions_hit = set()
                solos_hit = []
                for o in orders_served:
                    if o in order_region_map:
                        regions_hit.add(order_region_map[o])
                    else:
                        solos_hit.append(o)
                
                sr_lat, sr_lon = km_to_latlon(r["cx"], r["cy"], center_lat, center_lon)
                for r_id in regions_hit:
                    or_lat, or_lon = km_to_latlon(or_regions[r_id]["cx"], or_regions[r_id]["cy"], center_lat, center_lon)
                    folium.PolyLine([[sr_lat, sr_lon], [or_lat, or_lon]], color="#00ff88", weight=3, tooltip="1 Rider: Region\u2192Region").add_to(m)
                
                for o in solos_hit:
                    o_lat, o_lon = km_to_latlon(orders_km[o][0], orders_km[o][1], center_lat, center_lon)
                    folium.PolyLine([[sr_lat, sr_lon], [o_lat, o_lon]], color="#ffdd00", weight=2, tooltip="1 Rider: Region\u2192Solo Order").add_to(m)
                    
        for s in solo_shops:
            s_lat, s_lon = km_to_latlon(shops_km[s][0], shops_km[s][1], center_lat, center_lon)
            orders_served = [o for o, shp in o2s_map.items() if shp == s]
            regions_hit = set()
            solos_hit = []
            for o in orders_served:
                if o in order_region_map:
                    regions_hit.add(order_region_map[o])
                else:
                    solos_hit.append(o)
            
            for r_id in regions_hit:
                or_lat, or_lon = km_to_latlon(or_regions[r_id]["cx"], or_regions[r_id]["cy"], center_lat, center_lon)
                folium.PolyLine([[s_lat, s_lon], [or_lat, or_lon]], color="#ff8800", weight=2, tooltip="1 Rider: Solo Shop\u2192Region").add_to(m)
                
            for o in solos_hit:
                o_lat, o_lon = km_to_latlon(orders_km[o][0], orders_km[o][1], center_lat, center_lon)
                folium.PolyLine([[s_lat, s_lon], [o_lat, o_lon]], color="#ff2244", weight=1.5, tooltip="1 Rider: Solo\u2192Solo").add_to(m)

        title_html = f'''
        <div style="position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
             width: auto; height: auto; border: 2px solid darkgray; z-index: 9999; 
             background-color: white; opacity: 0.9; padding: 5px 15px; border-radius: 8px; font-weight: bold; text-align: center;">
             Absolute Riders Map | Minimum Riders Needed: {abs_riders}<br>
             Orders: {n_orders} | Shops: {n_shops} | Radius: 1.0 km
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))

        legend_html = '''
        <div style="position: fixed; 
             bottom: 50px; left: 50px; width: 220px; height: auto; 
             border:2px solid grey; z-index:9999; font-size:14px;
             background-color:white; opacity: 0.9; padding: 10px;">
             <b>Absolute Riders Legend</b><br>
             <i style="color:blue; font-size:16px;">&#9679;</i> Order<br>
             <i style="color:orange; font-size:16px;">&#9672;</i> Shop<br>
             <i style="border: 2px dashed cyan; display:inline-block; width:12px; height:12px; border-radius:50%;"></i> Order Region<br>
             <i style="border: 2px dashed orange; display:inline-block; width:12px; height:12px; border-radius:50%;"></i> Shop Region<br>
             &nbsp;<i style="border-top: 3px solid #00ff88; width:15px; display:inline-block"></i> Reg &rarr; Reg<br>
             &nbsp;<i style="border-top: 2px solid #ffdd00; width:15px; display:inline-block"></i> Reg &rarr; Solo Order<br>
             &nbsp;<i style="border-top: 2px solid #ff8800; width:15px; display:inline-block"></i> Solo Shop &rarr; Reg<br>
             &nbsp;<i style="border-top: 1.5px solid #ff2244; width:15px; display:inline-block"></i> Solo &rarr; Solo
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))

        return get_map_html(m)
    except Exception as e:
        return ('<div style="background:#0d1117;min-height:400px;display:flex;'
                'align-items:center;justify-content:center;color:#ff4757;'
                'font-size:14px;border-radius:8px;padding:20px;">'
                f'Absolute map error: {str(e)}</div>')

def make_drill_map(city, drill_num, curr_orders_gps, shops_gps, curr_riders_gps,
                   delivered_local, undelivered_local, rider_asgn,
                   idle_rids, or_regions, sr_regions, radius_km,
                   difficulty, n_total_orders):
    try:
        cfg = CITY_DATA[city]
        center_lat, center_lon = cfg["center"]
        m = folium.Map(location=cfg["center"], zoom_start=12, tiles="OpenStreetMap")
        radius_meters = radius_km * 1000

        for r in (or_regions or []):
            members = r.get("members", [])
            if len(members) >= 2:
                lat, lon = km_to_latlon(r["cx"], r["cy"], center_lat, center_lon)
                folium.Circle(
                    location=[lat, lon], radius=radius_meters, color="#00d4ff", 
                    fill=True, fill_opacity=0.08, dash_array="10",
                    tooltip=f"Order Region: {len(members)} orders"
                ).add_to(m)

        for r in (sr_regions or []):
            members = r.get("members", [])
            if len(members) >= 2:
                lat, lon = km_to_latlon(r["cx"], r["cy"], center_lat, center_lon)
                folium.Circle(
                    location=[lat, lon], radius=radius_meters, color="#ff9f43", 
                    fill=True, fill_opacity=0.08, dash_array="10",
                    tooltip=f"Shop Region: {len(members)} shops"
                ).add_to(m)

        for rider_idx, info in (rider_asgn or {}).items():
            if type(rider_idx) is not int:
                rider_idx = int(rider_idx)
            color = RIDER_COLORS[rider_idx % len(RIDER_COLORS)]
            if rider_idx < len(curr_riders_gps):
                r_gps = curr_riders_gps[rider_idx]
                for si in info.get("shops", []):
                    if si < len(shops_gps):
                        s_gps = shops_gps[si]
                        folium.PolyLine([r_gps, s_gps], color=color, weight=3, opacity=0.9).add_to(m)
                        for oi in info.get("orders", []):
                            if oi < len(curr_orders_gps):
                                o_gps = curr_orders_gps[oi]
                                folium.PolyLine([s_gps, o_gps], color=color, weight=2, opacity=0.7, dash_array="10, 5").add_to(m)

        for i, (lat, lon) in enumerate(curr_orders_gps):
            if i in delivered_local:
                folium.CircleMarker(
                    location=[lat, lon], radius=6, color="blue", fill=True, fill_opacity=0.9, tooltip=f"Order O{i+1} (Delivered)"
                ).add_to(m)
            else:
                folium.Marker(
                    location=[lat, lon],
                    icon=folium.DivIcon(
                        html=f'<div style="width: 16px; height: 16px; border-radius: 50%; background-color: red; border: 2px solid darkred; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: bold; color: white;">X</div>',
                        icon_anchor=(8, 8)
                    ),
                    tooltip=f"Order O{i+1} (Undelivered)"
                ).add_to(m)
                
        for i, (lat, lon) in enumerate(shops_gps):
            folium.Marker(
                location=[lat, lon],
                icon=folium.DivIcon(
                    html=f'<div style="width: 20px; height: 20px; background-color: orange; border: 2px solid darkorange; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: bold; color: white;">S{i+1}</div>',
                    icon_anchor=(10, 10)
                ),
                tooltip=f"Shop S{i+1}"
            ).add_to(m)

        for i, (lat, lon) in enumerate(curr_riders_gps):
            if i in idle_rids:
                folium.CircleMarker(
                    location=[lat, lon], radius=7, color="gray", fill=True, fill_opacity=0.9, tooltip=f"Rider R{i+1} (Idle)"
                ).add_to(m)
            else:
                color = RIDER_COLORS[i % len(RIDER_COLORS)]
                folium.Marker(
                    location=[lat, lon],
                    icon=folium.DivIcon(
                        html=f'<div style="font-size: 24px; color: {color}; text-shadow: -1px -1px 0 #000, 1px -1px 0 #000, -1px 1px 0 #000, 1px 1px 0 #000;">&#9733;</div>',
                        icon_anchor=(12, 12)
                    ),
                    tooltip=f"Rider R{i+1} (Active)"
                ).add_to(m)

        legend_html = '''
        <div style="position: fixed; 
             bottom: 50px; left: 50px; width: 170px; height: auto; 
             border:2px solid grey; z-index:9999; font-size:14px;
             background-color:white; opacity: 0.9; padding: 10px;">
             <b>Map Legend</b><br>
             <i style="color:blue; font-size:16px;">&#9679;</i> Delivered<br>
             <i style="color:red; font-size:16px;">X</i> Undelivered<br>
             <i style="color:green; font-size:16px;">&#9733;</i> Active Rider<br>
             <i style="color:gray; font-size:16px;">&#9679;</i> Idle Rider<br>
             &nbsp;<i style="border-top: 3px solid black; width:15px; display:inline-block"></i> R &rarr; S<br>
             &nbsp;<i style="border-top: 2px dashed black; width:15px; display:inline-block"></i> S &rarr; O<br>
             <i style="border: 2px dashed cyan; display:inline-block; width:12px; height:12px; border-radius:50%;"></i> Order Reg<br>
             <i style="border: 2px dashed orange; display:inline-block; width:12px; height:12px; border-radius:50%;"></i> Shop Reg
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))

        title_html = f'''
        <div style="position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
             width: auto; height: auto; border: 2px solid darkgray; z-index: 9999; 
             background-color: white; opacity: 0.9; padding: 5px 15px; border-radius: 8px; font-weight: bold;">
             Drill {drill_num} | Difficulty: {difficulty.upper()} | Delivered: {len(delivered_local)}
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))

        return get_map_html(m)
    except Exception as e:
        return ('<div style="background:#0d1117;min-height:400px;display:flex;'
                'align-items:center;justify-content:center;color:#ff4757;'
                'font-size:14px;border-radius:8px;padding:20px;">'
                f'Drill map error: {str(e)}</div>')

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

        html_str = make_initial_map(city, orders_gps, shops_gps, riders_gps)
        msg = (f"Location generated for {city}: {n_orders} orders, {n_shops} shops, {n_riders} riders.\n"
               "Ready to confirm and run simulation.")
        return html_str, msg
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
        
        o2s_map = _map_state.get("o2s_map")
        if not o2s_map or _map_state.get("n_orders") != n_orders or _map_state.get("n_shops") != n_shops:
            o2s_map = {}
            unassigned = list(range(n_orders))
            random.shuffle(unassigned)
            for s in range(n_shops):
                if unassigned:
                    o = unassigned.pop()
                    o2s_map[o] = s
            for o in unassigned:
                o2s_map[o] = random.randint(0, n_shops - 1)
            _map_state["o2s_map"] = o2s_map
            
        center_lat, center_lon = CITY_DATA[city]["center"]
        
        # Convert GPS to KM for original generator logic
        orders_km = [latlon_to_km(lat, lon, center_lat, center_lon) for lat, lon in orders_gps]
        shops_km = [latlon_to_km(lat, lon, center_lat, center_lon) for lat, lon in shops_gps]
        riders_km = [latlon_to_km(lat, lon, center_lat, center_lon) for lat, lon in riders_gps]

        # Phase 1: absolute riders
        gen.SHARED_O2S_MAP = o2s_map
        abs_res = compute_absolute_riders(orders_km, shops_km, radius=1.0)
        abs_riders = abs_res[0] if isinstance(abs_res, tuple) else abs_res
        or_regs_abs = abs_res[1] if isinstance(abs_res, tuple) else []
        sr_regs_abs = abs_res[2] if isinstance(abs_res, tuple) else []
        solo_orders_abs = abs_res[3] if isinstance(abs_res, tuple) else []
        solo_shops_abs = abs_res[4] if isinstance(abs_res, tuple) else []

        abs_map_html = make_absolute_map(
            city, abs_riders, n_orders, n_shops, orders_km, shops_km, o2s_map, 
            or_regs_abs, sr_regs_abs, solo_orders_abs, solo_shops_abs, 1.0, center_lat, center_lon
        )

        # Phase 2: difficulty + radius
        difficulty, radius = decide_difficulty(n_riders, abs_riders)

        # Phase 3: run drills
        reset_rewards()
        drill_htmls = []
        current_orders_km = list(orders_km)
        current_orders_indices = list(range(len(orders_km)))
        current_riders_km = list(riders_km)
        
        all_delivered_global = []
        drill_num = 0
        total_dist_traveled = 0.0
        done = False
        
        or_regs = []
        sr_regs = []

        global_rider_asgn = {}

        while not done and drill_num < 10 and current_orders_km:
            drill_num += 1
            
            local_o2s_map = {local_idx: o2s_map[global_idx] for local_idx, global_idx in enumerate(current_orders_indices)}
            
            context = {"o2s_map": local_o2s_map, "drill_num": drill_num}
            delivered_local, undelivered_local, rider_asgn, idle_rids, or_regs_drill, sr_regs_drill = \
                run_delivery_drill(current_orders_km, shops_km, current_riders_km, radius, context)
                
            or_regs = or_regs_drill
            sr_regs = sr_regs_drill

            if drill_num == 1:
                global_rider_asgn = rider_asgn

            # Map local -> global
            delivered_global = [current_orders_indices[i] for i in delivered_local]
            all_delivered_global.extend(delivered_global)

            # GPS for rendering the drill map and distance calculation
            curr_riders_gps = [km_to_latlon(x, y, center_lat, center_lon) for x, y in current_riders_km]
            curr_orders_gps = [km_to_latlon(x, y, center_lat, center_lon) for x, y in current_orders_km]

            # Cumulative distance using haversine on real coordinates
            for r_idx, info in rider_asgn.items():
                if r_idx < len(curr_riders_gps):
                    r_gps = curr_riders_gps[r_idx]
                    for si in info.get("shops", []):
                        if si < len(shops_gps):
                            s_gps = shops_gps[si]
                            total_dist_traveled += haversine_km(r_gps, s_gps)
                    for oi in info.get("orders", []):
                        if info.get("shops"):
                            si = info["shops"][0]
                            if si < len(shops_gps) and oi < len(curr_orders_gps):
                                s_gps = shops_gps[si]
                                o_gps = curr_orders_gps[oi]
                                total_dist_traveled += haversine_km(s_gps, o_gps)

            html_output = make_drill_map(
                city, drill_num,
                curr_orders_gps, shops_gps, curr_riders_gps,
                delivered_local, undelivered_local, rider_asgn, idle_rids,
                or_regs, sr_regs, radius, difficulty, len(current_orders_km)
            )
            drill_htmls.append(html_output)

            if not undelivered_local:
                done = True
                break

            # Next drill: delivered order positions -> new riders
            new_riders_km = [current_orders_km[i] for i in delivered_local]
            current_orders_km = [current_orders_km[i] for i in undelivered_local]
            current_orders_indices = [current_orders_indices[i] for i in undelivered_local]
            if new_riders_km:
                current_riders_km = new_riders_km

            if drill_num > 1:
                pass
                
            if not current_orders_km: done = True

        n_delivered = len(all_delivered_global)
        accuracy = round(n_delivered / max(n_orders, 1) * 100.0, 1)
        riders_used = len(rider_asgn) if drill_num == 1 else n_riders
        riders_used = max(1, riders_used)
        riders_saved = max(0, n_riders - riders_used)
        
        # Scoring
        raw_reward = REWARD_LOG.get("accumulated", 0.0)
        normalized_reward = math.tanh(raw_reward / 10.0)
        
        delivery_score = n_delivered / max(n_orders, 1)
        efficiency_score = riders_saved / max(n_riders, 1)
        drill_factor = max(0.0, 1.0 - (drill_num - 1) * 0.08)
        reward_component = (normalized_reward + 1) / 2
        
        episode_score = round(
            delivery_score * 0.45 + efficiency_score * 0.15 + 
            drill_factor * 0.15 + reward_component * 0.25, 4
        )

        update_agent_memory(difficulty, episode_score)
        
        last_10 = AGENT_MEMORY.get("last_10_scores", [])
        avg_last_10 = sum(last_10) / len(last_10) if last_10 else 0.0
        
        if len(last_10) >= 2:
            prev_avg = sum(last_10[:-1]) / (len(last_10) - 1)
            learning_event = "IMPROVED" if episode_score > prev_avg else "REGRESSED"
        else:
            learning_event = "LEARNING"

        # Baseline comparison based on real coordinates
        city_diff_lat = CITY_DATA[city]["lat_range"][1] - CITY_DATA[city]["lat_range"][0]
        city_diff_lon = CITY_DATA[city]["lon_range"][1] - CITY_DATA[city]["lon_range"][0]
        baseline_diag_km = haversine_km(
            (CITY_DATA[city]["lat_range"][0], CITY_DATA[city]["lon_range"][0]),
            (CITY_DATA[city]["lat_range"][1], CITY_DATA[city]["lon_range"][1])
        )
        baseline_dist = n_riders * baseline_diag_km * 0.5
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
            ["Total Reward Accumulated", str(round(raw_reward, 3))],
            ["", ""],
            ["--- SAVINGS ---", "---"],
            ["Fuel Saved (liters)", str(sav["fuel_L"])],
            ["CO2 Saved (kg)", str(sav["co2_kg"])],
            ["Cost Saved (INR)", str(sav["cost_INR"])],
            ["Energy Saved (MJ)", str(sav["energy_MJ"])],
            ["Orders per Active Rider", str(sav["orders_per_rider"])],
            ["Total Distance Traveled (km)", str(round(total_dist_traveled, 2))],
            ["", ""],
            ["--- AGENT LEARNING ---", "---"],
            ["Agent Total Runs", str(AGENT_MEMORY.get("total_runs", 0))],
            ["Agent Avg Score (last 10)", str(round(avg_last_10, 4))],
            ["Learning Event", learning_event],
            ["Region Success Rate", str(round(
                AGENT_MEMORY.get("region_success_rate", 0)*100, 1)) + "%"],
            ["Absolute Rider Breakdown", gen.LAST_BREAKDOWN_STRING],
        ]

        shop_to_orders_dict = {i: [] for i in range(n_shops)}
        for o, s in o2s_map.items():
            shop_to_orders_dict[int(s)].append(int(o))
            
        shop_to_riders_dict = {i: [] for i in range(n_shops)}
        rider_to_shop_dict = {i: None for i in range(n_riders)}
        rider_to_order_dict = {i: [] for i in range(n_riders)}

        for r_idx, info in global_rider_asgn.items():
            r_idx = int(r_idx)
            s_list = info.get("shops", [])
            o_list = info.get("orders", [])
            if s_list:
                rider_to_shop_dict[r_idx] = int(s_list[0])
                for s in s_list:
                    if r_idx not in shop_to_riders_dict[int(s)]:
                        shop_to_riders_dict[int(s)].append(r_idx)
            if o_list:
                rider_to_order_dict[r_idx] = [int(o) for o in o_list]
                
        sim_state = {
            "ready": True,
            "num_orders": n_orders,
            "num_shops": n_shops,
            "num_riders": n_riders,
            "order_positions": orders_gps,
            "shop_positions": shops_gps,
            "rider_positions": riders_gps,
            "order_to_shop": o2s_map,
            "shop_to_orders": shop_to_orders_dict,
            "shop_to_riders": shop_to_riders_dict,
            "rider_to_shop": rider_to_shop_dict,
            "rider_to_order": rider_to_order_dict,
        }

        html_out = (drill_htmls + [empty_drill_html()] * 5)[:5]
        status = (f"Agent task complete in {drill_num} drill(s). Score: {episode_score} | "
                  f"Accuracy: {accuracy}% | Fuel Saved: {sav['fuel_L']}L")

        return (
            pd.DataFrame(stats_rows, columns=["Metric", "Value"]),
            abs_map_html,
            html_out[0], html_out[1], html_out[2], html_out[3], html_out[4],
            status,
            sim_state
        )

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        err_df = pd.DataFrame([["Error", str(e)], ["Trace", tb[:300]]], columns=["Metric", "Value"])
        return (
            err_df,
            empty_drill_html("Absolute map error: " + str(e)),
            empty_drill_html(), empty_drill_html(), empty_drill_html(), empty_drill_html(), empty_drill_html(),
            f"Error: {str(e)}",
            {"ready": False}
        )

# ---- Gradio UI ----
with gr.Blocks(title="AgentDeli - Real Map") as demo:
    gr.Markdown("# AgentDeli - Interactive Last-Mile Delivery")
    
    with gr.Row():
        with gr.Column(scale=1):
            city_radio = gr.Radio(choices=CITY_LIST, value="Indore", label="City Selection")
            n_orders_input = gr.Slider(minimum=1, maximum=500, value=10, step=1, label="Orders")
            n_shops_input = gr.Slider(minimum=1, maximum=500, value=5, step=1, label="Shops")
            n_riders_input = gr.Slider(minimum=1, maximum=500, value=6, step=1, label="Riders")
            with gr.Row():
                gen_btn = gr.Button("Generate Location", variant="secondary")
                run_btn = gr.Button("Confirm & Run Simulation", variant="primary")
            status_box = gr.Textbox(label="Status", interactive=False)
        with gr.Column(scale=3):
            map_html = gr.HTML(label="Interactive City Map")

    gr.Markdown("---")
    stats_table = gr.Dataframe(label="Results & Environmental Impact")
    
    gr.Markdown("## Absolute Riders Map (Minimum Riders Calculation)")
    abs_map_display = gr.HTML(label="Absolute Riders Map")
    
    with gr.Row():
        d1 = gr.HTML(label="Drill 1")
        d2 = gr.HTML(label="Drill 2")
    with gr.Row():
        d3 = gr.HTML(label="Drill 3")
        d4 = gr.HTML(label="Drill 4")
    d5 = gr.HTML(label="Drill 5+")
    
    simulation_data_state = gr.State({"ready": False})

    with gr.Accordion("🔍 Entity Info Lookup", open=False):
        with gr.Row():
            lookup_type = gr.Radio(choices=["Order Address", "Shop", "Rider"], label="Select Entity Type", value="Order Address")
            lookup_num = gr.Number(value=1, minimum=1, precision=0, label="Enter Number (1-based)")
            lookup_btn = gr.Button("Look Up")
        lookup_res = gr.Textbox(label="Result", lines=4, interactive=False)

    with gr.Accordion("📏 Distance Calculator (Straight-Line)", open=False):
        with gr.Row():
            with gr.Column():
                dist_from_type = gr.Radio(choices=["Order Address", "Shop", "Rider"], label="From: Entity Type", value="Order Address")
                dist_from_num = gr.Number(value=1, minimum=1, precision=0, label="From: Number (1-based)")
            with gr.Column():
                dist_to_type = gr.Radio(choices=["Order Address", "Shop", "Rider"], label="To: Entity Type", value="Shop")
                dist_to_num = gr.Number(value=1, minimum=1, precision=0, label="To: Number (1-based)")
        dist_btn = gr.Button("Calculate Distance")
        with gr.Row():
            dist_res = gr.Textbox(label="Distance Result", lines=3, interactive=False)
            mini_map_html = gr.HTML(value="")

    def do_lookup(ent_type, ent_num, state):
        try:
            if not state or not state.get("ready"):
                return "Please run the simulation first."
            
            ent_num = int(ent_num)
            
            if ent_type == "Order Address":
                if not (1 <= ent_num <= state["num_orders"]):
                    return f"Invalid. Enter a number between 1 and {state['num_orders']}."
                idx = ent_num - 1
                lat, lon = state["order_positions"][idx]
                shop_idx = state["order_to_shop"].get(idx)
                if shop_idx is not None:
                    shop_str = f"#{shop_idx + 1}"
                else:
                    shop_str = "Unknown"
                return f"Order Address #{ent_num} | Position: ({lat:.4f}, {lon:.4f})\\nAssigned to: Shop {shop_str}"
                
            elif ent_type == "Shop":
                if not (1 <= ent_num <= state["num_shops"]):
                    return f"Invalid. Enter a number between 1 and {state['num_shops']}."
                idx = ent_num - 1
                lat, lon = state["shop_positions"][idx]
                orders_list = state["shop_to_orders"].get(idx, [])
                orders_str = str([oi + 1 for oi in orders_list])
                riders_list = state["shop_to_riders"].get(idx, [])
                if riders_list:
                    riders_str = str([ri + 1 for ri in riders_list])
                else:
                    riders_str = "None (no riders assigned)"
                return f"Shop #{ent_num} | Position: ({lat:.4f}, {lon:.4f})\\nDelivering orders to: {orders_str}\\nRiders assigned: {riders_str}"
                
            elif ent_type == "Rider":
                if not (1 <= ent_num <= state["num_riders"]):
                    return f"Invalid. Enter a number between 1 and {state['num_riders']}."
                idx = ent_num - 1
                lat, lon = state["rider_positions"][idx]
                shop_idx = state["rider_to_shop"].get(idx)
                if shop_idx is not None:
                    order_idx_list = state["rider_to_order"].get(idx, [])
                    if not order_idx_list:
                        order_str = "None"
                    elif len(order_idx_list) == 1:
                        order_str = f"Order Address #{order_idx_list[0] + 1}"
                    else:
                        order_str = "multiple orders"
                    return f"Rider #{ent_num} | Position: ({lat:.4f}, {lon:.4f})\\nAssigned to: Shop #{shop_idx + 1}\\nDelivering: {order_str}"
                else:
                    return f"Rider #{ent_num} | Position: ({lat:.4f}, {lon:.4f})\\nStatus: Idle (not assigned to any shop or order)"
        except Exception as e:
            return f"Error during lookup: {str(e)}"

    import folium
    from io import BytesIO

    def folium_to_html(fmap):
        try:
            html_bytes = fmap._repr_html_()
            # Wrap in a fixed-height div so it doesn't overflow
            return f'<div style="height:380px; width:100%;">{html_bytes}</div>'
        except Exception:
            return ""

    def do_distance_calc(ftype, fnum, ttype, tnum, state):
        try:
            if not state or not state.get("ready"):
                return "Please run the simulation first.", ""
                
            fnum, tnum = int(fnum), int(tnum)
            
            def get_lat_lon(etype, enum, state):
                if etype == "Order Address":
                    if not (1 <= enum <= state["num_orders"]): return None
                    return state["order_positions"][enum - 1]
                elif etype == "Shop":
                    if not (1 <= enum <= state["num_shops"]): return None
                    return state["shop_positions"][enum - 1]
                elif etype == "Rider":
                    if not (1 <= enum <= state["num_riders"]): return None
                    return state["rider_positions"][enum - 1]
                return None

            p1 = get_lat_lon(ftype, fnum, state)
            p2 = get_lat_lon(ttype, tnum, state)
            
            if p1 is None or p2 is None:
                return "Invalid input. Check entity numbers.", ""
                
            text_result = ""
            dist_km = 0.0
            if ftype == ttype and fnum == tnum:
                text_result = "Same entity selected on both sides. Distance = 0.000 km."
            else:
                dist_km = haversine_km(p1, p2)
                text_result = f"{ftype} #{fnum} \u2194 {ttype} #{tnum}\\nStraight-line distance: {dist_km:.3f} km\\n({dist_km * 1000:.1f} meters)\\nNote: This is displacement (straight-line), not road distance."
                
            # Create the minature map
            try:
                import folium
                all_lats = [p[0] for p in state["order_positions"]] + [p[0] for p in state["shop_positions"]] + [p[0] for p in state["rider_positions"]]
                all_lons = [p[1] for p in state["order_positions"]] + [p[1] for p in state["shop_positions"]] + [p[1] for p in state["rider_positions"]]
                
                mid_lat = sum(all_lats) / len(all_lats) if all_lats else 0
                mid_lon = sum(all_lons) / len(all_lons) if all_lons else 0
                
                fmap = folium.Map(location=[mid_lat, mid_lon], zoom_start=12, tiles="OpenStreetMap")
                
                # Plot all orders
                for i, (lat, lon) in enumerate(state["order_positions"]):
                    folium.CircleMarker(location=[lat, lon], radius=4, color='#3388ff', fill=True,
                        fill_color='#3388ff', fill_opacity=0.5, weight=1,
                        tooltip=f"Order #{i+1}").add_to(fmap)
                
                # Plot all shops
                for i, (lat, lon) in enumerate(state["shop_positions"]):
                    folium.CircleMarker(location=[lat, lon], radius=4, color='#ff8800', fill=True,
                        fill_color='#ff8800', fill_opacity=0.5, weight=1,
                        tooltip=f"Shop #{i+1}").add_to(fmap)
                
                # Plot all riders
                for i, (lat, lon) in enumerate(state["rider_positions"]):
                    folium.CircleMarker(location=[lat, lon], radius=4, color='#22aa22', fill=True,
                        fill_color='#22aa22', fill_opacity=0.5, weight=1,
                        tooltip=f"Rider #{i+1}").add_to(fmap)

                # Add highlighted entities
                entities_to_highlight = [(ftype, fnum, p1)]
                if not (ftype == ttype and fnum == tnum):
                    entities_to_highlight.append((ttype, tnum, p2))
                
                for entity_type, entity_number, (lat, lon) in entities_to_highlight:
                    folium.CircleMarker(
                        location=[lat, lon],
                        radius=10,
                        color='#FFD700',
                        fill=True,
                        fill_color='#FFD700',
                        fill_opacity=0.95,
                        weight=3,
                        tooltip=f"{entity_type} #{entity_number}"
                    ).add_to(fmap)
                    
                    folium.Marker(
                        location=[lat, lon],
                        icon=folium.DivIcon(
                            html=f'<div style="font-size:11px; font-weight:bold; color:#FFD700; text-shadow: 1px 1px 2px #000; white-space:nowrap;">{entity_type} #{entity_number}</div>',
                            icon_size=(120, 20),
                            icon_anchor=(0, 0)
                        )
                    ).add_to(fmap)

                # Draw golden line if not same entity
                if not (ftype == ttype and fnum == tnum):
                    folium.PolyLine(
                        locations=[p1, p2],
                        color='#FFD700',
                        weight=3,
                        dash_array=None,
                        tooltip=f"{dist_km:.3f} km"
                    ).add_to(fmap)

                # Fit bounds
                if all_lats and all_lons:
                    fmap.fit_bounds([[min(all_lats), min(all_lons)], [max(all_lats), max(all_lons)]])

                map_html_str = folium_to_html(fmap)
            except Exception as e:
                # Map error
                map_html_str = "<p style='color:red'>Map could not be generated.</p>"

            return text_result, map_html_str
            
        except Exception as e:
            return f"Error during distance calculation: {str(e)}", "<p style='color:red'>Map could not be generated.</p>"

    lookup_btn.click(do_lookup, [lookup_type, lookup_num, simulation_data_state], [lookup_res])
    dist_btn.click(do_distance_calc, [dist_from_type, dist_from_num, dist_to_type, dist_to_num, simulation_data_state], [dist_res, mini_map_html])

    gen_btn.click(generate_map, [city_radio, n_orders_input, n_shops_input, n_riders_input], [map_html, status_box])
    run_btn.click(run_agent, [city_radio, n_orders_input, n_shops_input, n_riders_input], 
                  [stats_table, abs_map_display, d1, d2, d3, d4, d5, status_box, simulation_data_state])
    
    demo.load(generate_map, [city_radio, n_orders_input, n_shops_input, n_riders_input], [map_html, status_box])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)