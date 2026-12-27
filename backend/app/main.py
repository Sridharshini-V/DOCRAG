"""DOCARG FastAPI application entrypoint."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS
from app.routes import chat, documents, health


def create_app() -> FastAPI:
    app = FastAPI(
        title="DOCARG API",
        description=(
            "Documentation-Oriented Augmentation & Retrieval Generation API "
            "powered by custom NLP, TF-IDF cosine retrieval, and grounded RAG."
        ),
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")

    @app.get("/")
    def root() -> dict:
        return {
            "name": "DOCARG",
            "full_name": "Documentation-Oriented Augmentation & Retrieval Generation",
            "docs_url": "/docs",
            "health_url": "/api/health",
        }

    return app


app = create_app()
