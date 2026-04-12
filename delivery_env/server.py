from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .env import DeliveryEnv
from .models import DeliveryAction

app = FastAPI(title="AgentDeli")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
env = DeliveryEnv()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/reset")
async def reset(task: str = "easy", city: str = "Indore"):
    obs = env.reset(task=task, city=city)
    return obs.model_dump()


@app.post("/step")
async def step(action: DeliveryAction):
    obs, reward, done, info = env.step(action)
    return {"observation": obs.model_dump(), "reward": reward.model_dump(), "done": done, "info": info}


@app.get("/state")
async def get_state():
    return env.state()


@app.get("/tasks")
async def tasks():
    return {"tasks": ["easy", "medium", "hard", "super_hard"]}
