from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import uvicorn
import traceback

from delivery_env.env import DeliveryEnv
from delivery_env.models import DeliveryAction

app = FastAPI(title="DeliveryEnv", description="Last-mile delivery routing RL environment", version="1.0.0")
env = DeliveryEnv()

@app.get("/")
async def root():
    return {
        "name": "delivery-routing-v1",
        "description": "Last-mile delivery routing RL environment",
        "endpoints": {
            "reset": "POST /reset?task_name=easy|medium|hard",
            "step": "POST /step",
            "state": "GET /state",
            "health": "GET /health"
        },
        "tasks": ["greedy_single_dispatch", "batch_routing_clusters", "conflict_optimal_routing"]
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/reset")
async def reset(task_name: str = "easy"):
    try:
        result = env.reset(task_name)
        if hasattr(result, 'model_dump'):
            return result.model_dump()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/step")
async def step(request: Request):
    try:
        body = await request.json()
        action = DeliveryAction(**body)
        result = env.step(action)
        if hasattr(result, 'model_dump'):
            return result.model_dump()
        return result
    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={
                "observation": env.state(),
                "reward": 0.0,
                "done": False,
                "info": {"error": str(e)}
            }
        )

@app.get("/state")
async def state():
    try:
        return env.state()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)

# Module entry point for python -m delivery_env.server
# uvicorn is called via __main__ above
