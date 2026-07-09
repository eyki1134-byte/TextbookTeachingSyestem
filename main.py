"""
RAG Multi-Agent Teaching System — Application Entry Point.

FastAPI server with LangGraph multi-agent orchestration for:
- Intelligent teaching (Lecturer Agent)
- Code generation & execution (Coder Agent)
- Exercise assessment (Evaluator Agent)

Usage:
    python main.py
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.responses import RedirectResponse

from src.config import HOST, PORT, DEBUG
from src.api.routes import router as api_router
from src.api.middleware import (
    init_components,
    LoggingMiddleware,
    get_retriever,
    get_memory_manager,
)

# ============================================================
# Logging Setup
# ============================================================
logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# ============================================================
# Application Lifecycle
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup application resources."""
    # Startup
    logger.info("=" * 60)
    logger.info("RAG Multi-Agent Teaching System Starting...")
    logger.info("=" * 60)
    init_components()
    logger.info("Application ready [OK]")
    yield
    # Shutdown
    logger.info("Application shutting down...")


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title="RAG Multi-Agent Teaching System",
    description="""
## 🎓 基于 LangGraph 的 RAG 多智能体教学系统

### 功能特性

- **📚 知识检索**: Parent-Child Chunk + BM25 + Embedding + Hybrid Search + RRF 重排序
- **🤖 多智能体**: 讲师 Agent / 代码 Agent / 测评 Agent，基于 LangGraph 编排
- **🧠 记忆管理**: Redis 长短期记忆机制，记录学习轨迹
- **⚖️ 自动评测**: LLM-Judge 对事实准确率、代码正确率、引用质量等自动评估
- **🐳 容器化**: Docker Compose 一键部署

### API 端点

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/chat` | 发送教学对话 |
| POST | `/api/v1/evaluate` | 评测回答质量 |
| POST | `/api/v1/index/build` | 构建文档索引 |
| GET  | `/api/v1/index/status` | 查看索引状态 |
| GET  | `/api/v1/user/{id}` | 查询用户学习档案 |
| GET  | `/api/v1/health` | 健康检查 |
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging middleware
app.add_middleware(LoggingMiddleware)

# API routes
app.include_router(api_router)

# Static files (frontend)
app.mount("/static", StaticFiles(directory="src/static"), name="static")


# Root redirect to frontend
@app.get("/", include_in_schema=False)
async def root_redirect():
    """Redirect root to the frontend page."""
    return RedirectResponse(url="/static/index.html")


# ============================================================
# Root Endpoint
# ============================================================

@app.get("/api/info")
async def system_info():
    """Root endpoint with system info."""
    retriever = get_retriever()
    memory = get_memory_manager()

    return {
        "name": "RAG Multi-Agent Teaching System",
        "version": "1.0.0",
        "description": "基于 LangGraph 的 RAG 多智能体教学系统",
        "features": {
            "retrieval": "Parent-Child Chunk + BM25 + FAISS + RRF",
            "agents": ["Lecturer", "Coder", "Evaluator"],
            "memory": "Redis (short-term + long-term)",
            "evaluation": "LLM-Judge (4 dimensions)",
        },
        "status": {
            "index_loaded": retriever is not None,
            "redis_connected": memory.is_available if memory else False,
        },
        "docs": "/docs",
        "health": "/api/v1/health",
    }


# ============================================================
# Main Entry Point
# ============================================================

if __name__ == "__main__":
    import uvicorn

    logger.info(f"Starting server on {HOST}:{PORT}")
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=DEBUG,
        log_level="debug" if DEBUG else "info",
    )
