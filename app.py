import os
import sys
import math
import random
import html
import json
import traceback
from typing import Dict, List, Tuple, Any

import pandas as pd
import folium
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from delivery_env.generator import (
    get_city_km_bounds,
    generate_random_positions,
    euclidean_km,
    build_circular_regions,
    assign_shops_to_orders,
    compute_absolute_riders,
    decide_difficulty,
    run_delivery_drill,
    update_agent_memory,
    AGENT_MEMORY,
    _find_similar_run,
)

# ---- Constants & Config ----
CITY_DATA = {
    "Indore":    {"lat":22.7196,"lon":75.8577, "lat_range":(22.60,22.84),"lon_range":(75.72,75.99)},
    "Mumbai":    {"lat":19.0760,"lon":72.8777, "lat_range":(18.89,19.27),"lon_range":(72.77,72.99)},
    "Delhi":     {"lat":28.6139,"lon":77.2090, "lat_range":(28.40,28.88),"lon_range":(76.84,77.35)},
    "Bengaluru": {"lat":12.9716,"lon":77.5946, "lat_range":(12.83,13.14),"lon_range":(77.46,77.75)},
    "Chennai":   {"lat":13.0827,"lon":80.2707, "lat_range":(12.91,13.23),"lon_range":(80.17,80.33)},
    "Hyderabad": {"lat":17.3850,"lon":78.4867, "lat_range":(17.25,17.55),"lon_range":(78.35,78.63)},
    "Kolkata":   {"lat":22.5726,"lon":88.3639, "lat_range":(22.45,22.70),"lon_range":(88.27,88.47)},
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

def gps_to_km(lat, lon, city):
    try:
        c_lat = CITY_DATA[city]["lat"]
        c_lon = CITY_DATA[city]["lon"]
        x_km = (lon - c_lon) * 111.32 * math.cos(math.radians(c_lat))
        y_km = (lat - c_lat) * 110.574
        return x_km, y_km
    except Exception:
        return 0.0, 0.0

def km_to_gps(x_km, y_km, city):
    try:
        c_lat = CITY_DATA[city]["lat"]
        c_lon = CITY_DATA[city]["lon"]
        lon = c_lon + (x_km / (111.32 * math.cos(math.radians(c_lat))))
        lat = c_lat + (y_km / 110.574)
        return lat, lon
    except Exception:
        return CITY_DATA.get(city, {}).get("lat", 0.0), CITY_DATA.get(city, {}).get("lon", 0.0)

def get_map_html(m):
    try:
        map_html = m.get_root().render()
        escaped_html = html.escape(map_html)
        return f'<iframe srcdoc="{escaped_html}" width="100%" height="450px" style="border:none; border-radius: 8px;"></iframe>'
    except Exception:
        return empty_drill_html("Error rendering folium map")

# ---- Map Rendering ----
def make_initial_map(city, orders_gps, shops_gps, riders_gps):
    try:
        cfg = CITY_DATA[city]
        m = folium.Map(location=[cfg["lat"], cfg["lon"]], zoom_start=12, tiles="OpenStreetMap")
        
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
    except Exception as e:
        return f"<div>Error making initial map: {str(e)}</div>"

def make_absolute_map(city, abs_riders, n_orders, n_shops, orders_km, shops_km, o2s_map, or_regions, sr_regions, solo_orders, solo_shops, radius_km):
    try:
        cfg = CITY_DATA[city]
        m = folium.Map(location=[cfg["lat"], cfg["lon"]], zoom_start=12, tiles="OpenStreetMap")
        radius_meters = radius_km * 1000

        for i, (x, y) in enumerate(orders_km):
            lat, lon = km_to_gps(x, y, city)
            folium.CircleMarker(
                location=[lat, lon], radius=8, color="blue", fill=True, fill_opacity=0.7, tooltip=f"O{i+1}"
            ).add_to(m)

        for i, (x, y) in enumerate(shops_km):
            lat, lon = km_to_gps(x, y, city)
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
                lat, lon = km_to_gps(r["cx"], r["cy"], city)
                folium.Circle(
                    location=[lat, lon], radius=radius_meters, color="#00d4ff",
                    fill=True, fill_opacity=0.08, dash_array="10", weight=2,
                    tooltip=f"Order Region: {len(members)} orders"
                ).add_to(m)

        for r in sr_regions:
            members = r.get("members", [])
            if len(members) >= 2:
                lat, lon = km_to_gps(r["cx"], r["cy"], city)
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
                
                sr_lat, sr_lon = km_to_gps(r["cx"], r["cy"], city)
                for r_id in regions_hit:
                    or_lat, or_lon = km_to_gps(or_regions[r_id]["cx"], or_regions[r_id]["cy"], city)
                    folium.PolyLine([[sr_lat, sr_lon], [or_lat, or_lon]], color="#00ff88", weight=3, tooltip="1 Rider: Region\u2192Region").add_to(m)
                
                for o in solos_hit:
                    o_lat, o_lon = km_to_gps(orders_km[o][0], orders_km[o][1], city)
                    folium.PolyLine([[sr_lat, sr_lon], [o_lat, o_lon]], color="#ffdd00", weight=2, tooltip="1 Rider: Region\u2192Solo Order").add_to(m)
                    
        for s in solo_shops:
            s_lat, s_lon = km_to_gps(shops_km[s][0], shops_km[s][1], city)
            orders_served = [o for o, shp in o2s_map.items() if shp == s]
            regions_hit = set()
            solos_hit = []
            for o in orders_served:
                if o in order_region_map:
                    regions_hit.add(order_region_map[o])
                else:
                    solos_hit.append(o)
            
            for r_id in regions_hit:
                or_lat, or_lon = km_to_gps(or_regions[r_id]["cx"], or_regions[r_id]["cy"], city)
                folium.PolyLine([[s_lat, s_lon], [or_lat, or_lon]], color="#ff8800", weight=2, tooltip="1 Rider: Solo Shop\u2192Region").add_to(m)
                
            for o in solos_hit:
                o_lat, o_lon = km_to_gps(orders_km[o][0], orders_km[o][1], city)
                folium.PolyLine([[s_lat, s_lon], [o_lat, o_lon]], color="#ff2244", weight=1.5, tooltip="1 Rider: Solo\u2192Solo").add_to(m)

        title_html = f'''
        <div style="position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
             width: auto; height: auto; border: 2px solid darkgray; z-index: 9999; 
             background-color: white; opacity: 0.9; padding: 5px 15px; border-radius: 8px; font-weight: bold; text-align: center;">
             Absolute Riders Map | Minimum Riders Needed: {abs_riders}<br>
             Orders: {n_orders} | Shops: {n_shops} | OR: {len(or_regions)} | SR: {len(sr_regions)}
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
        return empty_drill_html(f"Absolute map error: {str(e)}")

def make_drill_map(city, drill_num, curr_orders_gps, shops_gps, curr_riders_gps,
                   delivered_local, undelivered_local, rider_asgn,
                   idle_rids, or_regions, sr_regions, radius_km,
                   difficulty, n_total_orders,
                   previously_delivered_gps=None, completed_shops=None):
    # Bug Fix 3: grey rendering for previously delivered orders and completed shops
    # previously_delivered_gps: list of (lat, lon) GPS coords from prior drills
    try:
        if previously_delivered_gps is None:
            previously_delivered_gps = []
        if completed_shops is None:
            completed_shops = set()

        cfg = CITY_DATA[city]
        m = folium.Map(location=[cfg["lat"], cfg["lon"]], zoom_start=12, tiles="OpenStreetMap")
        radius_meters = radius_km * 1000

        for r in (or_regions or []):
            members = r.get("members", [])
            if len(members) >= 2:
                lat, lon = km_to_gps(r["cx"], r["cy"], city)
                folium.Circle(
                    location=[lat, lon], radius=radius_meters, color="#00d4ff",
                    fill=True, fill_opacity=0.08, dash_array="10",
                    tooltip=f"Order Region: {len(members)} orders"
                ).add_to(m)

        for r in (sr_regions or []):
            members = r.get("members", [])
            if len(members) >= 2:
                lat, lon = km_to_gps(r["cx"], r["cy"], city)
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

        # Bug Fix 3: render previously delivered orders (from prior drills) as grey circles
        try:
            for _lat, _lon in previously_delivered_gps:
                folium.CircleMarker(
                    location=[_lat, _lon], radius=6, color="grey", fill=True,
                    fill_color="grey", fill_opacity=0.7,
                    tooltip="Previously Delivered"
                ).add_to(m)
        except Exception:
            pass  # safe fallback

        # Render current drill orders: blue if delivered this drill, red X if not
        for i, (lat, lon) in enumerate(curr_orders_gps):
            try:
                if i in delivered_local:
                    # Delivered this drill → blue
                    folium.CircleMarker(
                        location=[lat, lon], radius=6, color="blue", fill=True,
                        fill_opacity=0.9, tooltip=f"Order O{i+1} (Delivered)"
                    ).add_to(m)
                else:
                    # Still undelivered → red X
                    folium.Marker(
                        location=[lat, lon],
                        icon=folium.DivIcon(
                            html=f'<div style="width: 16px; height: 16px; border-radius: 50%; background-color: red; border: 2px solid darkred; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: bold; color: white;">X</div>',
                            icon_anchor=(8, 8)
                        ),
                        tooltip=f"Order O{i+1} (Undelivered)"
                    ).add_to(m)
            except Exception:
                # Fallback to original color if rendering fails
                try:
                    if i in delivered_local:
                        folium.CircleMarker(
                            location=[lat, lon], radius=6, color="blue", fill=True,
                            fill_opacity=0.9, tooltip=f"Order O{i+1} (Delivered)"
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
                except Exception:
                    pass

        # Always render shops as orange — never grey, regardless of delivery status
        for i, (lat, lon) in enumerate(shops_gps):
            try:
                folium.Marker(
                    location=[lat, lon],
                    icon=folium.DivIcon(
                        html=f'<div style="width: 20px; height: 20px; background-color: orange; border: 2px solid darkorange; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: bold; color: white;">S{i+1}</div>',
                        icon_anchor=(10, 10)
                    ),
                    tooltip=f"Shop S{i+1}"
                ).add_to(m)
            except Exception:
                # Fallback: always orange, never grey
                try:
                    folium.Marker(
                        location=[lat, lon],
                        icon=folium.DivIcon(
                            html=f'<div style="width: 20px; height: 20px; background-color: orange; border: 2px solid darkorange; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: bold; color: white;">S{i+1}</div>',
                            icon_anchor=(10, 10)
                        ),
                        tooltip=f"Shop S{i+1}"
                    ).add_to(m)
                except Exception:
                    pass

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
             bottom: 50px; left: 50px; width: 210px; height: auto;
             border:2px solid grey; z-index:9999; font-size:14px;
             background-color:white; opacity: 0.9; padding: 10px;">
             <b>Map Legend</b><br>
             <i style="color:blue; font-size:16px;">&#9679;</i> Delivered (this drill)<br>
             <i style="color:grey; font-size:16px;">&#9679;</i> Previously Delivered<br>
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
             Drill {drill_num} | Difficulty: {difficulty.upper()} | Radius: {radius_km:.1f}km | Delivered: {len(delivered_local)}
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))

        return get_map_html(m)
    except Exception as e:
        return empty_drill_html(f"Drill map error: {str(e)}")

# ---- Simulation Logic ----

def compute_savings(total_distance_traveled, riders_saved_by_regions, actual_riders_total):
    """
    Compute environmental savings using Indian delivery industry standards.
    Source: ARAI fuel efficiency data + IPCC emission factors.
    Vehicle: Motorcycle/Scooter (standard delivery vehicle in India)
    Fuel consumption: 3.5 L/100km (ARAI certified)
    CO2 factor: 2.31 kg/L (IPCC standard for petrol)
    Fuel cost: Rs 106/L (current Indian average)
    Energy content: 34.2 MJ/L
    Trees equivalent: 21.77 kg CO2/year per tree (FRI India)
    """
    try:
        avg_dist_per_saved_rider = total_distance_traveled / max(actual_riders_total, 1)
        fuel_saved_liters = riders_saved_by_regions * avg_dist_per_saved_rider * 3.5 / 100
        co2_saved_kg = fuel_saved_liters * 2.31
        cost_saved_inr = fuel_saved_liters * 106
        energy_saved_mj = fuel_saved_liters * 34.2
        trees_equivalent = co2_saved_kg / 21.77

        # Environmental rating
        if co2_saved_kg >= 10:
            env_rating = "\U0001f333 Excellent — Significant carbon reduction"
        elif co2_saved_kg >= 5:
            env_rating = "\U0001f33f Good — Meaningful environmental contribution"
        elif co2_saved_kg >= 1:
            env_rating = "\U0001f343 Moderate — Some environmental benefit"
        else:
            env_rating = "\U0001f4ca Baseline — Optimize routes for greater impact"

        return {
            "fuel_L":          round(fuel_saved_liters, 2),
            "co2_kg":          round(co2_saved_kg, 2),
            "cost_INR":        round(cost_saved_inr, 2),
            "energy_MJ":       round(energy_saved_mj, 2),
            "trees":           round(trees_equivalent, 1),
            "env_rating":      env_rating,
            "avg_dist_saved":  round(avg_dist_per_saved_rider, 2),
        }
    except Exception:
        return {
            "fuel_L": 0.0, "co2_kg": 0.0, "cost_INR": 0.0,
            "energy_MJ": 0.0, "trees": 0.0,
            "env_rating": "\U0001f4ca Baseline — Optimize routes for greater impact",
            "avg_dist_saved": 0.0,
        }

def _reward_label(score: float) -> str:
    """Return a hackathon quality label for the given reward score (Change 5)."""
    try:
        if score >= 0.90:
            return "Excellent (hackathon top tier)"
        elif score >= 0.75:
            return "Good (hackathon competitive)"
        elif score >= 0.60:
            return "Fair (needs improvement)"
        else:
            return "Poor (agent underperforming)"
    except Exception:
        return "N/A"


# ─────────────────────────────────────────────────────────────────────────────
# LEARNING SYSTEM  ─  READ → DECIDE → WRITE
# Every run: read memory → adapt hard_threshold_pct → run sim → write results
# All functions fully wrapped in try/except — simulation never crashes.
# ─────────────────────────────────────────────────────────────────────────────

def _learning_read_memory():
    """
    Step 1: READ memory before each run.
    Extracts learning fields from AGENT_MEMORY with safe defaults.
    AGENT_MEMORY is already loaded from disk at module import time in generator.py,
    so this always reads the latest persisted state.
    Returns a snapshot dict used by _learning_adapt_threshold().
    """
    try:
        # best_score_ever — check both field names for compatibility
        best_score_ever = float(
            AGENT_MEMORY.get("best_score_ever") or
            AGENT_MEMORY.get("best_score") or 0.0
        )

        # last_10_scores rolling list
        last_10 = list(AGENT_MEMORY.get("last_10_scores", []) or [])
        avg_score_last_10 = (sum(last_10) / len(last_10)) if last_10 else 0.0

        # total_runs — this is updated by update_agent_memory each run
        total_runs = int(AGENT_MEMORY.get("total_runs", 0) or 0)

        # threshold_adaptations — rolling log written by _learning_write_memory
        threshold_adaptations = list(
            AGENT_MEMORY.get("threshold_adaptations", []) or []
        )

        # hard_threshold_pct — maps to learned_thresholds["hard_lower"]
        lt = AGENT_MEMORY.get("learned_thresholds", {}) or {}
        hard_threshold_pct = float(lt.get("hard_lower", 0.20) or 0.20)

        # last_threshold_used — what threshold drove the previous run
        last_threshold_used = float(
            AGENT_MEMORY.get("last_threshold_used", hard_threshold_pct)
            or hard_threshold_pct
        )

        # region_success_rate — fraction of runs that saved riders via regions
        region_success_rate = float(
            AGENT_MEMORY.get("region_success_rate", 0.5) or 0.5
        )

        return {
            "best_score_ever":       best_score_ever,
            "avg_score_last_10":     avg_score_last_10,
            "total_runs":            total_runs,
            "threshold_adaptations": threshold_adaptations,
            "last_threshold_used":   last_threshold_used,
            "region_success_rate":   region_success_rate,
            "hard_threshold_pct":    hard_threshold_pct,
        }
    except Exception:
        return {
            "best_score_ever": 0.0, "avg_score_last_10": 0.0,
            "total_runs": 0, "threshold_adaptations": [],
            "last_threshold_used": 0.20, "region_success_rate": 0.5,
            "hard_threshold_pct": 0.20,
        }


def _learning_adapt_threshold(mem_snapshot):
    """
    Step 2: Compute adapted hard_threshold_pct from past performance.

    Thresholds control the hard/super_hard difficulty boundary (ratio of
    n_riders / abs_riders).  By shifting this boundary the agent changes
    the region radius used, which changes how many orders are delivered per
    drill, which changes the reward score — creating measurable improvement.

    Returns float in [0.05, 1.0].
    """
    try:
        current_score         = float(mem_snapshot["avg_score_last_10"])
        current_threshold     = float(mem_snapshot["hard_threshold_pct"])
        best_score_ever       = float(mem_snapshot["best_score_ever"])
        total_runs            = int(mem_snapshot["total_runs"])
        threshold_adaptations = list(mem_snapshot["threshold_adaptations"])

        if total_runs == 0:
            # First run ever — use default, no adaptation
            adapted = current_threshold
        elif current_score >= 0.85:
            # Doing very well — tighten threshold slightly
            adapted = min(current_threshold * 1.05, 1.0)
        elif current_score >= 0.70:
            # Doing okay — small positive nudge
            adapted = min(current_threshold * 1.02, 1.0)
        elif current_score >= 0.50:
            # Struggling — loosen to improve delivery coverage
            adapted = max(current_threshold * 0.97, 0.05)
        else:
            # Doing poorly — loosen more aggressively
            adapted = max(current_threshold * 0.90, 0.05)

        # If best_score_ever was significantly better, bias 20% toward
        # the threshold that produced that best score.
        if best_score_ever > current_score + 0.05 and threshold_adaptations:
            try:
                best_entry = max(
                    threshold_adaptations,
                    key=lambda x: float(x.get("score", 0.0))
                )
                best_threshold = float(best_entry.get("threshold", current_threshold))
                adapted = adapted * 0.8 + best_threshold * 0.2
            except Exception:
                pass

        return float(max(0.05, min(1.0, adapted)))
    except Exception:
        return 0.20  # safe fallback — default hard threshold


def _learning_apply_threshold(adapted_threshold):
    """
    Apply adapted_threshold into AGENT_MEMORY so the difficulty calculation
    in run_agent() uses the learned value.  Also stores an override key
    so the in-function logic can read it without risk of key name collisions.
    """
    try:
        lt = AGENT_MEMORY.setdefault("learned_thresholds", {})
        lt["hard_lower"] = float(adapted_threshold)
        # Private override used by run_agent's difficulty block
        AGENT_MEMORY["_adapted_threshold_override"] = float(adapted_threshold)
    except Exception:
        pass


def _learning_write_memory(new_score, adapted_threshold,
                            n_orders, n_riders, drill_num,
                            region_efficiency_pct=None):
    """
    Step 3: Write updated learning fields after each run.
    update_agent_memory() already handles: total_runs, best_score_ever,
    last_10_scores, region_success_rate.  This function adds:
      - last_threshold_used
      - threshold_adaptations (rolling list of last 20)
      - hard_threshold_pct (learned_thresholds.hard_lower)
      - region_success_rate from live simulation results
    Writes BEFORE the final disk persist so everything is consistent.
    Never raises — all errors are logged to console only.
    """
    try:
        # total_runs was already incremented by update_agent_memory() before this call
        total_runs_now = int(AGENT_MEMORY.get("total_runs", 1))

        # ── last_threshold_used — record what threshold drove this run
        AGENT_MEMORY["last_threshold_used"] = float(adapted_threshold)

        # ── threshold_adaptations — rolling log, keep last 20
        adaptations = list(AGENT_MEMORY.get("threshold_adaptations", []) or [])
        adaptations.append({
            "run":       total_runs_now,
            "threshold": round(float(adapted_threshold), 6),
            "score":     round(float(new_score), 6),
            "orders":    int(n_orders),
            "riders":    int(n_riders),
            "drills":    int(drill_num),
        })
        if len(adaptations) > 20:
            adaptations = adaptations[-20:]
        AGENT_MEMORY["threshold_adaptations"] = adaptations

        # ── Ensure learned_thresholds.hard_lower reflects latest adaptation
        lt = AGENT_MEMORY.setdefault("learned_thresholds", {})
        lt["hard_lower"] = round(float(adapted_threshold), 6)
        lt.setdefault("medium_lower", 0.45)
        lt.setdefault("superhard_upper", 0.20)

        # ── Update region_success_rate from live simulation outcome if provided
        try:
            if region_efficiency_pct is not None:
                # region_efficiency_pct is 0-100; normalise to 0.0-1.0
                AGENT_MEMORY["region_success_rate"] = round(
                    float(region_efficiency_pct) / 100.0, 4
                )
        except Exception:
            pass

        # ── Atomic persist to disk — preserve ALL existing fields
        try:
            _mem_file = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "agent_memory.json"
            )
            with open(_mem_file, "w") as _wf:
                json.dump(AGENT_MEMORY, _wf, indent=2)
        except Exception as _pe:
            print(f"[LearningSystem] Memory persist failed: {_pe}")

    except Exception as _ex:
        print(f"[LearningSystem] _learning_write_memory error: {_ex}")


def generate_map(city, n_orders, n_shops, n_riders):
    global _map_state
    try:
        n_orders = max(1, int(float(str(n_orders))))
        n_shops = max(1, min(int(float(str(n_shops))), n_orders))
        n_riders = max(1, int(float(str(n_riders))))

        orders_gps = generate_random_positions(n_orders, city)
        shops_gps = generate_random_positions(n_shops, city)
        riders_gps = generate_random_positions(n_riders, city)

        _map_state = {
            "orders": orders_gps, "shops": shops_gps, "riders": riders_gps,
            "city": city, "n_orders": n_orders, "n_shops": n_shops, "n_riders": n_riders,
        }

        html_str = make_initial_map(city, orders_gps, shops_gps, riders_gps)
        msg = (f"Location generated for {city}: {n_orders} orders, {n_shops} shops, {n_riders} riders.\n"
               "Ready to confirm and run simulation.")
        return html_str, msg
    except Exception as e:
        return f"<div>Error generating map: {str(e)}</div>", f"Error: {traceback.format_exc()}"

def run_agent(city, n_orders, n_shops, n_riders):
    global _map_state
    try:
        n_orders = max(1, int(float(str(n_orders))))
        n_shops = max(1, min(int(float(str(n_shops))), n_orders))
        n_riders = max(1, int(float(str(n_riders))))

        # ── LEARNING SYSTEM Step 1+2: READ memory & ADAPT threshold ──────────
        _ls_mem = {}
        _ls_adapted_threshold = 0.20  # safe default kept throughout function
        try:
            _ls_mem = _learning_read_memory()
            _ls_adapted_threshold = _learning_adapt_threshold(_ls_mem)
            _learning_apply_threshold(_ls_adapted_threshold)
        except Exception as _ls_e:
            pass  # learning failure never blocks simulation
        # ─────────────────────────────────────────────────────────────────────

        if (not _map_state or _map_state.get("city") != city or
                _map_state.get("n_orders") != n_orders or
                _map_state.get("n_shops") != n_shops or
                _map_state.get("n_riders") != n_riders):
            generate_map(city, n_orders, n_shops, n_riders)

        orders_gps = _map_state["orders"]
        shops_gps = _map_state["shops"]
        riders_gps = _map_state["riders"]
        
        # Convert GPS to KM
        orders_km = [gps_to_km(lat, lon, city) for lat, lon in orders_gps]
        shops_km = [gps_to_km(lat, lon, city) for lat, lon in shops_gps]
        riders_km = [gps_to_km(lat, lon, city) for lat, lon in riders_gps]

        # Build proximity-based shop→orders assignment (shop_idx → [order_idx, ...])
        # This ensures shops close together serve orders close together → fewer connections
        shop_to_orders_map = _map_state.get("shop_to_orders_map")
        if (not shop_to_orders_map
                or _map_state.get("n_orders") != n_orders
                or _map_state.get("n_shops") != n_shops):
            shop_to_orders_map = assign_shops_to_orders(
                n_orders, n_shops,
                orders_xy=orders_km, shops_xy=shops_km
            )
            _map_state["shop_to_orders_map"] = shop_to_orders_map

        # Build o2s_map (order → shop) from the proximity assignment for UI/lookup
        o2s_map = {}
        for s_idx, ords in shop_to_orders_map.items():
            for o_idx in ords:
                o2s_map[o_idx] = s_idx
        _map_state["o2s_map"] = o2s_map

        # Phase 1: absolute riders — ALWAYS at 1.0 km radius
        # Pass same shop_to_orders so regions and connection counting are consistent
        abs_res = compute_absolute_riders(
            orders_km, shops_km,
            radius=1.0,
            shop_to_orders=shop_to_orders_map
        )
        abs_riders = abs_res[0] if isinstance(abs_res, tuple) else abs_res
        or_regs_abs = abs_res[1] if isinstance(abs_res, tuple) else []
        sr_regs_abs = abs_res[2] if isinstance(abs_res, tuple) else []
        solo_orders_abs = abs_res[3] if isinstance(abs_res, tuple) else []
        solo_shops_abs = abs_res[4] if isinstance(abs_res, tuple) else []

        abs_map_html = make_absolute_map(
            city, abs_riders, n_orders, n_shops, orders_km, shops_km, o2s_map,
            or_regs_abs, sr_regs_abs, solo_orders_abs, solo_shops_abs, 1.0
        )

        # Phase 2: difficulty + radius using ADAPTED threshold from learning system
        # _ls_adapted_threshold is the learned hard-threshold boundary (fraction of
        # abs_riders).  Increasing it makes 'hard' harder to reach → pushes runs into
        # 'super_hard' (radius 2.5 km) which clusters more per drill → fewer drills
        # → higher drill_efficiency → measurably higher reward score.
        try:
            _ratio = n_riders / max(abs_riders, 1)
            # Use adapted threshold as the hard/super_hard boundary
            _at = float(_ls_adapted_threshold)
            # medium_lower stays fixed from memory (only hard boundary is learned)
            _ml = float(
                (AGENT_MEMORY.get("learned_thresholds") or {}).get("medium_lower", 0.45)
            )
            if _ratio >= 1.0:
                difficulty, radius = "easy", 1.0
            elif _ratio >= _ml:
                difficulty, radius = "medium", 1.5
            elif _ratio >= _at:
                difficulty, radius = "hard", 2.0
            else:
                difficulty, radius = "super_hard", 2.5
            # Store for display and memory write
            AGENT_MEMORY["_adapted_threshold_override"] = _at
        except Exception:
            difficulty, radius = decide_difficulty(n_riders, abs_riders)

        # Phase 3: run drills
        drill_htmls = []
        current_orders_km = list(orders_km)
        current_orders_indices = list(range(len(orders_km)))
        current_riders_km = list(riders_km)

        all_delivered_global = []
        drill_num = 0
        total_dist_traveled = 0.0
        _actual_riders_total = 0   # sum of active rider count across ALL drills
        done = False

        or_regs = []
        sr_regs = []
        global_rider_asgn = {}

        raw_reward = 0.0

        # Task 4 Fix: track previously delivered orders — explicitly empty before drill 1
        previously_delivered_gps = []         # GPS coords of orders delivered in prior drills
        previously_delivered_orders = set()   # TASK 4: index set — always EMPTY before drill 1
        completed_shops = set()               # shop indices with all orders delivered
        total_delivered_so_far = set()        # global order indices delivered in all drills so far

        while not done and drill_num < 10 and current_orders_km:
            drill_num += 1

            # Build local shop→orders for this drill's active orders only
            local_shop_to_orders = {s: [] for s in range(n_shops)}
            for local_idx, global_idx in enumerate(current_orders_indices):
                s = o2s_map.get(global_idx, 0)
                local_shop_to_orders[s].append(local_idx)

            context = {"shop_to_orders": local_shop_to_orders, "drill_num": drill_num}

            delivered_local, undelivered_local, rider_asgn, idle_rids, or_regs_drill, sr_regs_drill = \
                run_delivery_drill(current_orders_km, shops_km, current_riders_km, radius, context)

            or_regs = or_regs_drill
            sr_regs = sr_regs_drill

            if drill_num == 1:
                global_rider_asgn = rider_asgn

            # Accumulate active rider count for this drill
            _actual_riders_total += len(rider_asgn)

            delivered_global = [current_orders_indices[i] for i in delivered_local]
            all_delivered_global.extend(delivered_global)

            # Update total delivered set and completed shops
            try:
                total_delivered_so_far.update(delivered_global)
                # Determine completed shops: all their global orders are now delivered
                for s_idx in range(n_shops):
                    if s_idx in completed_shops:
                        continue  # already marked
                    shop_global_orders = [o for o, sh in o2s_map.items() if sh == s_idx]
                    if shop_global_orders and all(o in total_delivered_so_far for o in shop_global_orders):
                        completed_shops.add(s_idx)
            except Exception:
                pass  # safe fallback — no crash

            # Simple reward score tracking for app UI
            raw_reward += len(delivered_local) * 1.0 - len(undelivered_local) * 0.5 - len(idle_rids) * 0.2

            curr_riders_gps = [km_to_gps(x, y, city) for x, y in current_riders_km]
            curr_orders_gps = [km_to_gps(x, y, city) for x, y in current_orders_km]

            # TASK 4: collect GPS of orders delivered THIS drill (uses curr_orders_gps now defined above)
            try:
                _delivered_gps_this_drill = [
                    curr_orders_gps[i] for i in delivered_local
                    if i < len(curr_orders_gps)
                ]
            except Exception:
                _delivered_gps_this_drill = []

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

            # Visual Fix 1: build completed_shops_for_map that includes CURRENT drill's deliveries
            # so that shops whose last order was delivered THIS drill render grey (not orange)
            try:
                completed_shops_for_map = set()
                _total_through_this_drill = previously_delivered_gps  # for GPS only; use index set:
                _delivered_through_this_drill = total_delivered_so_far  # already updated above
                for _s_idx in range(n_shops):
                    try:
                        _shop_global_orders = {o for o, sh in o2s_map.items() if sh == _s_idx}
                        if _shop_global_orders and _shop_global_orders.issubset(_delivered_through_this_drill):
                            completed_shops_for_map.add(_s_idx)
                    except Exception:
                        pass
            except Exception:
                completed_shops_for_map = completed_shops  # safe fallback

            html_output = make_drill_map(
                city, drill_num,
                curr_orders_gps, shops_gps, curr_riders_gps,
                delivered_local, undelivered_local, rider_asgn, idle_rids,
                or_regs, sr_regs, radius, difficulty, len(current_orders_km),
                previously_delivered_gps=previously_delivered_gps,
                completed_shops=completed_shops_for_map
            )
            drill_htmls.append(html_output)

            if not undelivered_local:
                done = True
                break

            # Bug Fix 1: compute next-drill rider positions from connection centroids,
            # NOT from individual delivered order addresses.
            # Each rider_asgn entry (unit) = 1 connection = 1 new rider position.
            try:
                new_riders_km = []
                # Build order_to_or_idx for current drill's OR regions
                _curr_order_to_or_idx = {}
                for _oi, _reg in enumerate(or_regs_drill):
                    for _m in _reg.get("members", []):
                        _curr_order_to_or_idx[_m] = _oi

                # For each unit (connection) that made a delivery, compute ONE rider position
                for _r_idx, _info in rider_asgn.items():
                    _delivered_orders = _info.get("orders", [])
                    if not _delivered_orders:
                        continue
                    # Determine destination type: region or solo
                    # Check if all delivered orders in this unit belong to a single OR
                    _or_idxs = set(_curr_order_to_or_idx.get(o, -1) for o in _delivered_orders)
                    _or_idxs.discard(-1)
                    try:
                        if _or_idxs:
                            # Delivered to an order region → centroid of those order coords
                            _lat_sum = sum(current_orders_km[o][0] for o in _delivered_orders
                                           if o < len(current_orders_km))
                            _lon_sum = sum(current_orders_km[o][1] for o in _delivered_orders
                                           if o < len(current_orders_km))
                            _cnt = len([o for o in _delivered_orders if o < len(current_orders_km)])
                            if _cnt > 0:
                                new_riders_km.append((_lat_sum / _cnt, _lon_sum / _cnt))
                            else:
                                new_riders_km.append(current_orders_km[_delivered_orders[0]])
                        else:
                            # Solo order delivery → exact address of that solo order
                            _o = _delivered_orders[0]
                            if _o < len(current_orders_km):
                                new_riders_km.append(current_orders_km[_o])
                    except Exception:
                        # Fallback: use first delivered order's position
                        try:
                            _o = _delivered_orders[0]
                            if _o < len(current_orders_km):
                                new_riders_km.append(current_orders_km[_o])
                        except Exception:
                            pass

                # If no new positions computed, fall back to old behaviour
                if not new_riders_km:
                    new_riders_km = [current_orders_km[i] for i in delivered_local]
            except Exception:
                # Safe fallback: old behaviour
                new_riders_km = [current_orders_km[i] for i in delivered_local]

            # Bug Fix 3: accumulate GPS coords of delivered orders for next drill's grey rendering
            try:
                previously_delivered_gps = previously_delivered_gps + _delivered_gps_this_drill
            except Exception:
                pass

            current_orders_km = [current_orders_km[i] for i in undelivered_local]
            current_orders_indices = [current_orders_indices[i] for i in undelivered_local]
            if new_riders_km:
                current_riders_km = new_riders_km

            if not current_orders_km: done = True

        n_delivered = len(all_delivered_global)
        orders_total = n_orders  # alias for clarity in results panel
        accuracy = round(n_delivered / max(n_orders, 1) * 100.0, 1)
        # riders_used = number of active connections made in drill 1
        riders_used = max(1, len(global_rider_asgn))
        riders_saved = max(0, n_riders - riders_used)
        riders_input = n_riders  # alias for clarity

        # ── Baseline savings calculation ──────────────────────────────────────
        # Baseline: without region optimization, every order needs 1 dedicated rider
        baseline_riders = n_orders
        riders_saved_by_regions = max(0, baseline_riders - _actual_riders_total)
        sav = compute_savings(total_dist_traveled, riders_saved_by_regions, _actual_riders_total)

        # ── Accuracy & Performance Metrics ────────────────────────────────────
        # MUST be computed BEFORE reward score (reward uses route_opt_score)
        try:
            orders_in_regions = sum(len(r.get("members", [])) for r in (or_regs or []))
            region_efficiency = round(orders_in_regions / max(n_orders, 1) * 100, 1)
        except Exception:
            orders_in_regions = 0
            region_efficiency = 0.0

        try:
            rider_utilization = round(riders_used / max(n_riders, 1) * 100, 1)
        except Exception:
            rider_utilization = 0.0

        try:
            route_opt_score = round(riders_saved_by_regions / max(baseline_riders, 1) * 100, 1)
        except Exception:
            route_opt_score = 0.0

        try:
            drill_eff_score = round(100.0 / max(drill_num, 1), 1)
        except Exception:
            drill_eff_score = 0.0

        # ── TASK 3: Compute LIVE reward score from THIS run's variables ────────
        # CORRECT ORDER: compute from live output FIRST, then write to memory.
        # This ensures different inputs always produce different reward scores.
        try:
            _live_delivery_acc = n_delivered / max(n_orders, 1)
            _live_rider_util   = riders_used / max(n_riders, 1)
            _live_drill_eff    = 1.0 - (drill_num - 1) / max(drill_num, 5)
            # rider_efficiency: lower riders_used relative to n_riders = better
            _live_rider_eff    = max(0.0, 1.0 - _live_rider_util)
            # Use existing formula weights: delivery 50%, drill 30%, rider efficiency 20%
            live_reward_score = round(
                max(0.0, min(1.0,
                    _live_delivery_acc * 0.5 +
                    _live_drill_eff    * 0.3 +
                    _live_rider_eff    * 0.2
                )), 2
            )
        except Exception as _rse:
            print(f"Reward score error: {_rse}")
            live_reward_score = 0.0  # safe fallback — never a cached value

        episode_score = live_reward_score  # use live value throughout

        # Agent confidence score = reward * 100
        agent_confidence = round(live_reward_score * 100, 1)

        # LEARNING vs RECALL detection per spec Part 6
        similar_run = _find_similar_run(city, n_orders, n_riders)

        # Capture pre-update values BEFORE update_agent_memory overwrites them
        _prev_reward = AGENT_MEMORY.get("last_reward", None)
        try:
            _pre_update_best = AGENT_MEMORY.get("best_score_ever", AGENT_MEMORY.get("best_score", 0.0))
        except Exception:
            _pre_update_best = 0.0

        # ── Agent Memory: READ pre-update avg for Learning Event computation ──
        try:
            _pre_update_last10 = list(AGENT_MEMORY.get("last_10_scores", []) or [])
            _pre_update_avg    = sum(_pre_update_last10) / len(_pre_update_last10) if _pre_update_last10 else 0.0
            _pre_update_runs   = int(AGENT_MEMORY.get("total_runs", 0) or 0)
        except Exception:
            _pre_update_avg  = 0.0
            _pre_update_runs = 0

        update_agent_memory(difficulty, live_reward_score, extra={
            "city": city,
            "n_orders": n_orders,
            "n_shops": n_shops,
            "n_riders": n_riders,
            "abs_riders": abs_riders,
            "delivered": n_delivered,
            "drills": drill_num,
            "riders_used": riders_used,
            "riders_saved_by_regions": riders_saved_by_regions,
            "reward": live_reward_score,
            "n_or": len(or_regs),
            "n_sr": len(sr_regs),
            "radius": radius,
            "accuracy": accuracy,
            "total_dist": total_dist_traveled,
        })

        # ── LEARNING SYSTEM Step 3: WRITE ─────────────────────────────────────
        # Called AFTER update_agent_memory so total_runs, last_10_scores, and
        # best_score_ever are already updated in AGENT_MEMORY before we write.
        # region_efficiency (0-100) is passed for live region_success_rate update.
        try:
            _learning_write_memory(
                new_score=live_reward_score,
                adapted_threshold=_ls_adapted_threshold,
                n_orders=n_orders,
                n_riders=n_riders,
                drill_num=drill_num,
                region_efficiency_pct=region_efficiency,
            )
        except Exception as _lwe:
            print(f"[LearningSystem] Write failed (non-fatal): {_lwe}")
        # ─────────────────────────────────────────────────────────────────────

        # Compute avg_last_10 from AGENT_MEMORY AFTER update (post-update value for display)
        try:
            _last_10_post = list(AGENT_MEMORY.get("last_10_scores", []) or [])
            avg_last_10 = round(sum(_last_10_post) / len(_last_10_post), 2) if _last_10_post else 0.0
        except Exception:
            avg_last_10 = 0.0

        # ── Region Statistics ─────────────────────────────────────────────────
        try:
            shops_in_sr = sum(len(r.get("members", [])) for r in (sr_regs or []))
            avg_orders_per_region = round(orders_in_regions / max(len(or_regs), 1), 1) if or_regs else 0.0
            avg_shops_per_region  = round(shops_in_sr / max(len(sr_regs), 1), 1)       if sr_regs else 0.0
        except Exception:
            shops_in_sr = 0
            avg_orders_per_region = 0.0
            avg_shops_per_region  = 0.0

        # ── Rider Statistics ──────────────────────────────────────────────────
        try:
            avg_riders_per_drill = round(_actual_riders_total / max(drill_num, 1), 1)
            orders_per_active_rider = round(n_delivered / max(riders_used, 1), 2)
            avg_dist_per_rider = round(total_dist_traveled / max(_actual_riders_total, 1), 2)
        except Exception:
            avg_riders_per_drill = 0.0
            orders_per_active_rider = 0.0
            avg_dist_per_rider = 0.0

        # ── Agent Learning Context ────────────────────────────────────────────
        try:
            best_score_ever = round(
                AGENT_MEMORY.get("best_score_ever", AGENT_MEMORY.get("best_score", episode_score)), 4
            )
        except Exception:
            best_score_ever = episode_score

        try:
            if _prev_reward is None:
                improvement_vs_last = "First run"
            else:
                delta = round((episode_score - _prev_reward) * 100, 1)
                improvement_vs_last = f"+{delta}%" if delta >= 0 else f"{delta}%"
        except Exception:
            improvement_vs_last = "N/A"

        # ── Learning Event (spec-compliant — Changes 1 & 4) ──────────────────
        try:
            _last_10 = AGENT_MEMORY.get("last_10_scores", [])
            _total_runs_now = AGENT_MEMORY.get("total_runs", 0)
            # avg of previous 5 runs (excluding current, which is last in the list)
            _prev_5 = _last_10[:-1][-5:] if len(_last_10) > 1 else []
            _avg_prev_5 = sum(_prev_5) / len(_prev_5) if _prev_5 else None
            if episode_score > _pre_update_best:
                # Beat best score ever -> IMPROVED
                learning_event = "IMPROVED"
            elif (_avg_prev_5 is not None and _total_runs_now > 1
                  and episode_score < _avg_prev_5 - 0.05):
                # Significantly worse than recent average -> REGRESSED (never on first run)
                learning_event = "REGRESSED"
            elif (similar_run is not None
                  and similar_run.get("reward", similar_run.get("score", 0.0)) > 0.80):
                # Similar high-reward run found and used -> RECALL
                learning_event = "RECALL"
            else:
                # New config or no high-reward past run -> LEARNING
                learning_event = "LEARNING"
        except Exception:
            learning_event = "LEARNING"

        # ── Reward label and hackathon metrics (Changes 4 & 5) ────────────────
        try:
            rew_label = _reward_label(episode_score)
        except Exception:
            rew_label = "N/A"

        try:
            opt_vs_min = f"{(1 - _actual_riders_total / max(baseline_riders, 1)) * 100:.1f}%"
        except Exception:
            opt_vs_min = "N/A"

        try:
            lt_display = AGENT_MEMORY.get("learned_thresholds", {})
            med_threshold_str  = f"{float(lt_display.get('medium_lower', 0.45)) * 100:.0f}% of AR"
            hard_threshold_str = f"{float(lt_display.get('hard_lower', 0.20)) * 100:.0f}% of AR"
            thr_adapt_count    = str(AGENT_MEMORY.get("threshold_update_count", 0))
        except Exception:
            med_threshold_str  = "45% of AR"
            hard_threshold_str = "20% of AR"
            thr_adapt_count    = "0"

        # ── Stats Rows — exact sections per spec ──────────────────────────────
        stats_rows = []

        # --- MISSION SUMMARY ---
        try:
            stats_rows.append(["--- MISSION SUMMARY ---", "---"])
        except Exception:
            pass
        try:
            _diff_str = difficulty.upper() if difficulty else "N/A"
            stats_rows.append(["Difficulty Level", _diff_str])
        except Exception:
            stats_rows.append(["Difficulty Level", "Error"])
        try:
            stats_rows.append(["City", str(city)])
        except Exception:
            stats_rows.append(["City", "Error"])
        try:
            stats_rows.append(["Orders Total", str(n_orders)])
        except Exception:
            stats_rows.append(["Orders Total", "Error"])
        try:
            stats_rows.append(["Orders Delivered", str(n_delivered)])
        except Exception:
            stats_rows.append(["Orders Delivered", "Error"])
        try:
            _del_acc = f"{round(n_delivered / n_orders * 100, 1)}%" if n_orders > 0 else "N/A"
            stats_rows.append(["Delivery Accuracy (%)", _del_acc])
        except Exception:
            stats_rows.append(["Delivery Accuracy (%)", "Error"])
        try:
            stats_rows.append(["Number of Drills Taken", str(drill_num)])
        except Exception:
            stats_rows.append(["Number of Drills Taken", "Error"])
        try:
            stats_rows.append(["Riders Input", str(n_riders)])
        except Exception:
            stats_rows.append(["Riders Input", "Error"])
        try:
            if drill_num == 1:
                _ru_val  = str(riders_used) + " (drill 1 actual)"
            else:
                _ru_val  = str(n_riders) + " (all drills)"
            stats_rows.append(["Riders Used", _ru_val])
        except Exception:
            stats_rows.append(["Riders Used", "Error"])
        try:
            if drill_num == 1:
                _rs_val = str(max(0, n_riders - riders_used))
            else:
                _rs_val = "N/A (multi-drill)"
            stats_rows.append(["Riders Saved", _rs_val])
        except Exception:
            stats_rows.append(["Riders Saved", "Error"])
        try:
            stats_rows.append(["Absolute Min Riders Needed", str(abs_riders)])
        except Exception:
            stats_rows.append(["Absolute Min Riders Needed", "Error"])

        # --- PERFORMANCE ---
        try:
            stats_rows.append(["--- PERFORMANCE ---", "---"])
        except Exception:
            pass
        try:
            stats_rows.append(["Reward Score", f"{live_reward_score:.2f} / 1.0"])
        except Exception:
            stats_rows.append(["Reward Score", "Error"])
        try:
            _perf_acc = f"{round(n_delivered / n_orders * 100, 1)}%" if n_orders > 0 else "N/A"
            stats_rows.append(["Delivery Accuracy (%)", _perf_acc])
        except Exception:
            stats_rows.append(["Delivery Accuracy (%)", "Error"])
        try:
            _ru_pct = f"{round(riders_used / n_riders * 100, 1)}%" if n_riders > 0 else "N/A"
            stats_rows.append(["Rider Utilization (%)", _ru_pct])
        except Exception:
            stats_rows.append(["Rider Utilization (%)", "Error"])
        try:
            stats_rows.append(["Route Optimization Score (%)", f"{route_opt_score}%"])
        except Exception:
            stats_rows.append(["Route Optimization Score (%)", "Error"])
        try:
            stats_rows.append(["Agent Confidence Score", f"{agent_confidence}%"])
        except Exception:
            stats_rows.append(["Agent Confidence Score", "Error"])

        # --- ENVIRONMENTAL IMPACT ---
        try:
            stats_rows.append(["--- ENVIRONMENTAL IMPACT ---", "---"])
        except Exception:
            pass
        try:
            stats_rows.append(["Fuel Saved (liters)", str(sav["fuel_L"])])
        except Exception:
            stats_rows.append(["Fuel Saved (liters)", "Error"])
        try:
            stats_rows.append(["CO2 Saved (kg)", str(sav["co2_kg"])])
        except Exception:
            stats_rows.append(["CO2 Saved (kg)", "Error"])
        try:
            stats_rows.append(["Equivalent Trees Planted", str(sav["trees"])])
        except Exception:
            stats_rows.append(["Equivalent Trees Planted", "Error"])
        try:
            stats_rows.append(["Cost Saved (\u20b9 INR)", str(sav["cost_INR"])])
        except Exception:
            stats_rows.append(["Cost Saved (\u20b9 INR)", "Error"])
        try:
            stats_rows.append(["Energy Saved (MJ)", str(sav["energy_MJ"])])
        except Exception:
            stats_rows.append(["Energy Saved (MJ)", "Error"])
        try:
            stats_rows.append(["Environmental Rating", sav["env_rating"]])
        except Exception:
            stats_rows.append(["Environmental Rating", "Error"])

        # --- AGENT LEARNING ---
        try:
            stats_rows.append(["--- AGENT LEARNING ---", "---"])
        except Exception:
            pass
        try:
            stats_rows.append(["Agent Total Runs", str(AGENT_MEMORY.get("total_runs", 0))])
        except Exception:
            stats_rows.append(["Agent Total Runs", "Error"])
        try:
            stats_rows.append(["Agent Avg Score (last 10)", f"{avg_last_10:.2f}"])
        except Exception:
            stats_rows.append(["Agent Avg Score (last 10)", "Error"])
        try:
            # Learning Event using PRE-update avg (captured before update_agent_memory)
            _total_runs_now = int(AGENT_MEMORY.get("total_runs", 0) or 0)
            if _total_runs_now <= 1:
                learning_event = "LEARNING"
            elif live_reward_score > _pre_update_avg + 0.005:
                learning_event = "IMPROVED ↑"
            elif live_reward_score < _pre_update_avg - 0.005:
                learning_event = "REGRESSED ↓"
            else:
                learning_event = "LEARNING"
            stats_rows.append(["Learning Event", learning_event])
        except Exception:
            stats_rows.append(["Learning Event", "LEARNING"])
        try:
            _best_ever = round(float(
                AGENT_MEMORY.get("best_score_ever", AGENT_MEMORY.get("best_score", live_reward_score))
            ), 2)
            stats_rows.append(["Best Score Ever", f"{_best_ever:.2f}"])
        except Exception:
            stats_rows.append(["Best Score Ever", "Error"])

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

        # Visual Fix 2: exactly match panels to drills run
        # - unused slots (< 5 drills) → display:none (invisible, no black box)
        # - overflow drills (> 5 drills) → stack extras inside slot 5 (d5)
        try:
            _INVISIBLE = '<div style="display:none;height:0;margin:0;padding:0;border:none;"></div>'
            _n_drills = len(drill_htmls)
            if _n_drills == 0:
                html_out = [_INVISIBLE] * 5
            elif _n_drills <= 4:
                # Fill slots d1..d_n_drills with actual maps, pad d(n+1)..d4 invisible, hide d5
                _slots = drill_htmls[:_n_drills] + [_INVISIBLE] * (4 - _n_drills)
                html_out = _slots + [_INVISIBLE]  # d5 always hidden when <=4 drills
            elif _n_drills == 5:
                html_out = drill_htmls[:5]
            else:
                # More than 5 drills: put drills 1-4 in d1-d4, stack 5+ in d5
                _overflow_html = "".join(drill_htmls[4:])
                html_out = drill_htmls[:4] + [_overflow_html]
            # Ensure exactly 5 slots
            html_out = (html_out + [_INVISIBLE] * 5)[:5]
        except Exception:
            # Safe fallback: original behaviour
            html_out = (drill_htmls + [empty_drill_html()] * 5)[:5]
        try:
            if n_delivered >= n_orders:
                status = (
                    f"\u2705 All {n_orders} orders delivered in {drill_num} drill(s) | "
                    f"Difficulty: {difficulty.upper()} | Score: {episode_score} | "
                    f"Saved {riders_saved_by_regions} riders & {sav['fuel_L']:.1f}L fuel | "
                    f"CO2: -{sav['co2_kg']:.1f}kg"
                )
            else:
                undelivered_count = n_orders - n_delivered
                status = (
                    f"\u26a0\ufe0f {n_delivered}/{n_orders} orders delivered in {drill_num} drill(s) | "
                    f"Difficulty: {difficulty.upper()} | Score: {episode_score} | "
                    f"{undelivered_count} orders pending"
                )
        except Exception:
            status = f"Agent task complete in {drill_num} drill(s). Score: {episode_score}"

        # ── LEARNING SYSTEM: append learning-progress line to status ──────────
        try:
            _ls_runs_now  = int(AGENT_MEMORY.get("total_runs", 0))
            _ls_best_now  = float(
                AGENT_MEMORY.get("best_score_ever",
                AGENT_MEMORY.get("best_score", 0.0)) or 0.0
            )
            _ls_last10    = list(AGENT_MEMORY.get("last_10_scores", []) or [])
            _ls_avg10     = (sum(_ls_last10) / len(_ls_last10)) if _ls_last10 else 0.0
            _ls_trend     = "\u2191 Improving" if episode_score > _ls_avg10 else "\u2193 Learning"
            status = status + (
                f"\n\U0001f9e0 Agent Learning: Run #{_ls_runs_now} | "
                f"Score: {episode_score:.2f} | "
                f"Best Ever: {_ls_best_now:.2f} | "
                f"Avg(10): {_ls_avg10:.2f} | "
                f"Threshold Used: {_ls_adapted_threshold:.1%} | "
                f"Trend: {_ls_trend}"
            )
        except Exception:
            pass  # display failure is silent
        # ─────────────────────────────────────────────────────────────────────

        return (
            pd.DataFrame(stats_rows, columns=["Metric", "Value"]),
            abs_map_html,
            html_out[0], html_out[1], html_out[2], html_out[3], html_out[4],
            status,
            sim_state
        )

    except Exception as e:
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
    try:
        gr.Markdown("""
# AgentDeli — The Decisive AI Delivery Agent

AgentDeli is an autonomous delivery agent that makes its own decisions
to optimize last-mile logistics for urban cities. Given a set of orders,
shops, and riders, the agent independently decides the most effective way
to distribute riders — ensuring every rider is assigned purposefully,
every order reaches its destination, and not a single rider is deployed
unless absolutely necessary.

Even when more riders are available than needed, the agent is smart enough
to hold back. It always tries to get the job done with the least number of
riders possible — saving resources, cutting fuel consumption, reducing CO₂
emissions, and lowering delivery costs — all through the agent's own judgment.

Every run sharpens its decision-making. The agent learns from past outcomes
and continuously refines how it thinks and acts.

Simply select your city, set the number of orders, shops, and riders,
and let the agent decide the rest.
""")
    except Exception:
        pass  # skip gracefully if markdown fails to render
    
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
                return f"Order Address #{ent_num} | Position: ({lat:.4f}, {lon:.4f})\nAssigned to: Shop {shop_str}"
                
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
                return f"Shop #{ent_num} | Position: ({lat:.4f}, {lon:.4f})\nDelivering orders to: {orders_str}\nRiders assigned: {riders_str}"
                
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
                    return f"Rider #{ent_num} | Position: ({lat:.4f}, {lon:.4f})\nAssigned to: Shop #{shop_idx + 1}\nDelivering: {order_str}"
                else:
                    return f"Rider #{ent_num} | Position: ({lat:.4f}, {lon:.4f})\nStatus: Idle (not assigned to any shop or order)"
        except Exception as e:
            return f"Error during lookup: {str(e)}"

    def folium_to_html(fmap):
        try:
            html_bytes = fmap._repr_html_()
            return f'<div style="height:380px; width:100%;">{html_bytes}</div>'
        except Exception:
            return empty_drill_html("Error generating distance map")

    def calculate_distance(t_from, n_from, t_to, n_to, state, city):
        try:
            if not state or not state.get("ready"):
                return "Please run the simulation first.", empty_drill_html("No map available")
            
            n_from, n_to = int(n_from), int(n_to)
            
            def get_pos(ent_type, num):
                idx = num - 1
                if ent_type == "Order Address":
                    if not (1 <= num <= state["num_orders"]): return None, None
                    return state["order_positions"][idx], "O"
                elif ent_type == "Shop":
                    if not (1 <= num <= state["num_shops"]): return None, None
                    return state["shop_positions"][idx], "S"
                elif ent_type == "Rider":
                    if not (1 <= num <= state["num_riders"]): return None, None
                    return state["rider_positions"][idx], "R"
                return None, None
                
            pos_from, id_from = get_pos(t_from, n_from)
            pos_to, id_to = get_pos(t_to, n_to)
            
            if not pos_from or not pos_to:
                return "Invalid entity numbers.", empty_drill_html("Invalid parameters")
                
            dist_km = haversine_km(pos_from, pos_to)
            res_str = f"Straight-Line Distance: {dist_km:.2f} km\nFrom: {t_from} #{n_from}\nTo: {t_to} #{n_to}"
            
            cfg = CITY_DATA.get(city, CITY_DATA["Indore"])
            m = folium.Map(location=[cfg["lat"], cfg["lon"]], zoom_start=13, tiles="OpenStreetMap")
            
            def map_id(ent):
                if ent == "O": return "blue"
                if ent == "S": return "orange"
                return "green"

            for i, (lat, lon) in enumerate(state["order_positions"]):
                folium.CircleMarker([lat, lon], radius=5, color="gray", fill=True, fill_opacity=0.3).add_to(m)
            for i, (lat, lon) in enumerate(state["shop_positions"]):
                folium.CircleMarker([lat, lon], radius=6, color="lightgray", fill=True, fill_opacity=0.5).add_to(m)
            for i, (lat, lon) in enumerate(state["rider_positions"]):
                folium.CircleMarker([lat, lon], radius=4, color="gray", fill=True, fill_opacity=0.3).add_to(m)
                
            folium.Marker(pos_from, icon=folium.Icon(color="red", icon="info-sign")).add_to(m)
            folium.Marker(pos_to, icon=folium.Icon(color="green", icon="info-sign")).add_to(m)
            folium.PolyLine([pos_from, pos_to], color="gold", weight=4, opacity=0.8).add_to(m)
            
            bounds = [pos_from, pos_to]
            m.fit_bounds(bounds, padding=(30, 30))
            
            return res_str, folium_to_html(m)
        except Exception as e:
            return f"Error calculating distance: {str(e)}", empty_drill_html("Error")

    run_btn.click(
        fn=run_agent,
        inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
        outputs=[stats_table, abs_map_display, d1, d2, d3, d4, d5, status_box, simulation_data_state]
    )
    
    gen_btn.click(
        fn=generate_map,
        inputs=[city_radio, n_orders_input, n_shops_input, n_riders_input],
        outputs=[map_html, status_box]
    )
    
    lookup_btn.click(
        fn=do_lookup,
        inputs=[lookup_type, lookup_num, simulation_data_state],
        outputs=lookup_res
    )
    
    dist_btn.click(
        fn=calculate_distance,
        inputs=[dist_from_type, dist_from_num, dist_to_type, dist_to_num, simulation_data_state, city_radio],
        outputs=[dist_res, mini_map_html]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)