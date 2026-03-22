import logging
import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Configure logging FIRST
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger("api.main")

from api.routes.query import router as query_router
from api.routes.upload import router as upload_router
from api.routes.status import router as status_router
from shared.mongo_client import get_collection

app = FastAPI(
    title="RAG Chatbot API",
    description="Multi-Agent RAG system with Kafka ingestion and dual-LLM verification",
    version="2.0.0"
)

# CORS
CORS_ORIGINS = os.getenv(
    "CORS_ORIGINS",
    "http://127.0.0.1:3001,http://localhost:3001,http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:8001,http://localhost:8001,http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:3000,http://localhost:3000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

app.include_router(query_router)
app.include_router(upload_router)
app.include_router(status_router)


@app.get("/health")
def health_check():
    mongo_ok = get_collection() is not None
    return {
        "status": "healthy" if mongo_ok else "degraded",
        "version": "2.0.0",
        "mongodb": "connected" if mongo_ok else "disconnected",
    }


# Serve frontend static files (MUST be last — catches all unmatched routes)
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
