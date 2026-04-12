---
title: AgentDeli
emoji: "\U0001F69A"
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
python_version: "3.11"
---

# AgentDeli - Adaptive Delivery Routing AI Agent

Real-world last-mile delivery routing for Indian cities.

## Action Space
Dict: rider_id -> {shop_id, order_ids}

## Observation Space
Dict: orders, shops, riders, order_regions, shop_regions, assignments, delivered, undelivered, drill, score

## Tasks
- easy: riders >= absolute minimum
- medium: riders 45-99% of minimum
- hard: riders 20-44% of minimum
- super_hard: riders < 20% of minimum

## Setup
Environment variables: OPENAI_API_KEY, API_BASE_URL, MODEL_NAME, HF_TOKEN

## Baseline Scores
easy: ~0.83, medium: ~0.97, hard: ~0.79, super_hard: ~0.98