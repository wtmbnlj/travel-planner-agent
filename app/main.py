from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.config import settings
from app.db import close_db, init_db
from app.llm.graph import build_graph
from app.llm.llm import get_tools
from app.llm.llm import router as llm_router

DB_URL = settings.DATABASE_URL
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    try:
        tools = await get_tools()
        wf = build_graph(tools)
        async with AsyncPostgresSaver.from_conn_string(DB_URL) as memory:
            await memory.setup()
            app.state.graph_app = wf.compile(checkpointer=memory)
            yield
    finally:
        await close_db()


app = FastAPI(title="行程助手", lifespan=lifespan)
app.include_router(llm_router)

# 静态前端：/ui/ 打开即用
if STATIC_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(STATIC_DIR), html=True), name="ui")


@app.get("/", include_in_schema=False)
async def index():
    if STATIC_DIR.is_dir():
        return RedirectResponse(url="/ui/")
    return {"docs": "/docs"}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
