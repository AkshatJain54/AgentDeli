---
title: AgentDeli
emoji: 🚚
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
python_version: "3.11"
---

# AgentDeli — Adaptive Delivery Routing AI Agent

Last-mile delivery routing environment. AI agent assigns riders to shops and order addresses on real Indian city maps.

## Action Space
Dict: rider_id → {shop_id, order_ids}

## Observation Space
Dict: orders, shops, riders, order_regions, shop_regions, assignments, delivered, undelivered, drill, score

## Tasks
- easy: riders >= absolute minimum
- medium: riders 45-99% of minimum
- hard: riders 20-44% of minimum
- super_hard: riders < 20% of minimum

## Setup
Environment variables needed: OPENAI_API_KEY, API_BASE_URL, MODEL_NAME, HF_TOKEN

## Baseline Scores
easy: ~0.79, medium: ~0.46, hard: ~0.53, super_hard: ~0.17
