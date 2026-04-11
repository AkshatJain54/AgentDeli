import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import os
from delivery_env.env import DeliveryEnv
from delivery_env.models import DeliveryAction

app = FastAPI(
    title="DeliveryEnv",
    description="Last-mile delivery routing RL environment",
    version="1.0.0"
)

env = DeliveryEnv()

os.makedirs("static", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    index_path = os.path.join("static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "name": "delivery-routing-v1",
        "version": "1.0.0",
        "description": "Last-mile delivery routing RL environment",
        "status": "running",
        "endpoints": {
            "health": "GET /health",
            "reset": "POST /reset?task_name=easy|medium|hard",
            "step": "POST /step",
            "state": "GET /state",
            "docs": "GET /docs"
        }
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/reset")
async def reset(task_name: str = "easy"):
    try:
        obs = env.reset(task_name)
        return obs.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/step")
async def step(request: Request):
    try:
        body = await request.json()
        if "assignments" not in body:
            return JSONResponse(status_code=200, content={
                "observation": env.state(),
                "reward": 0.0,
                "done": False,
                "info": {"error": "Missing 'assignments' key in action"}
            })
        action = DeliveryAction(**body)
        result = env.step(action)
        return result.model_dump()
    except Exception as e:
        return JSONResponse(status_code=200, content={
            "observation": env.state(),
            "reward": 0.0,
            "done": False,
            "info": {"error": str(e)}
        })

@app.get("/state")
async def state():
    try:
        return env.state()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
