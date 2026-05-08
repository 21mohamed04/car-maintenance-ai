from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import logging

from config import settings
from utils.logger import setup_logger
from analyze_problem import router as analyze_router

logger = setup_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("🚀 Car Problem Analyzer Service Starting...")
    logger.info(f"   Environment : {settings.ENVIRONMENT}")
    logger.info(f"   Port        : {settings.API_PORT}")
    logger.info("=" * 60)
    yield
    logger.info("🛑 Shutdown complete")


app = FastAPI(
    title="Car Problem Analyzer",
    description="Arabic NLP service for diagnosing car problems using AraBERT",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze_router)


@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "service": "Car Problem Analyzer",
        "version": "2.0.0",
        "environment": settings.ENVIRONMENT,
    }


@app.exception_handler(500)
async def internal_error_handler(request: Request, exc: Exception):
    logger.error(f"Internal server error: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )
