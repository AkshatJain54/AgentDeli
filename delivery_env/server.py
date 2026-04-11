"""FastAPI server exposing OpenEnv-compliant endpoints for AgentDeli."""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

from .env import DeliveryEnv
from .models import DeliveryAction

app = FastAPI(title="AgentDeli", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

env = DeliveryEnv()


@app.get("/")
async def root():
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    return {"status": "AgentDeli running", "version": "1.0"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/reset")
async def reset(
    task: str = "easy",
    n_orders: int = None,
    n_shops: int = None,
    n_riders: int = None,
):
    try:
        obs = env.reset(
            task=task, n_orders=n_orders, n_shops=n_shops, n_riders=n_riders
        )
        return obs.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step")
async def step(action: DeliveryAction):
    try:
        obs, reward, done, info = env.step(action)
        return {
            "observation": obs.model_dump(),
            "reward": reward.model_dump(),
            "done": done,
            "info": info,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state")
async def get_state():
    try:
        return env.state()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tasks")
async def list_tasks():
    return {"tasks": ["easy", "medium", "hard", "super_hard"]}
