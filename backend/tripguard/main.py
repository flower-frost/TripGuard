"""FastAPI application factory with lifespan cleanup, localhost CORS, late agent hook & SPA mount."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tripguard.api.router import (
    create_backend_router,
    register_exception_handlers,
    register_unavailable_agent_routes,
)
from tripguard.service import TripGuardService
from tripguard.storage import PlanRepository, SQLitePlanRepository

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:8080",
    "http://localhost:8080",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = _REPO_ROOT / "data" / "tripguard.sqlite3"
DEFAULT_FRONTEND_DIR = _REPO_ROOT / "frontend"


def _resolve_cors_origins(override: list[str] | tuple[str, ...] | None = None) -> list[str]:
    if override is not None:
        return list(override)
    raw = os.environ.get("TRIPGUARD_CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


class _LazySQLiteRepository:
    """Defers opening SQLite until first access or lifespan startup and supports clean reopen."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._inner: SQLitePlanRepository | None = None

    def _ensure(self) -> SQLitePlanRepository:
        if self._inner is None or self._inner.is_closed:
            self._inner = SQLitePlanRepository(self._db_path)
        return self._inner

    def reopen(self) -> None:
        self._ensure()

    def get(self, plan_id: str):
        return self._ensure().get(plan_id)

    def create_plan(self, **kwargs):
        return self._ensure().create_plan(**kwargs)

    def update_plan(self, **kwargs):
        return self._ensure().update_plan(**kwargs)

    def close(self) -> None:
        if self._inner is not None and not self._inner.is_closed:
            self._inner.close()


def create_app(
    *,
    repository: PlanRepository | None = None,
    db_path: str | Path | None = None,
    frontend_dir: Path | None = None,
    cors_origins: list[str] | tuple[str, ...] | None = None,
    benchmark_summary_path: Path | None = None,
) -> FastAPI:
    """Create and configure the TripGuard FastAPI application."""
    resolved_db = (
        str(db_path)
        if db_path is not None
        else os.environ.get("TRIPGUARD_DB_PATH", str(DEFAULT_DB_PATH))
    )
    owns_repository = repository is None
    lazy_repo = _LazySQLiteRepository(resolved_db) if owns_repository else None
    initial_repo: PlanRepository = repository if repository is not None else lazy_repo  # type: ignore[assignment]
    service = TripGuardService(
        repository=initial_repo,
        executor=None,
        benchmark_summary_path=benchmark_summary_path,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if lazy_repo is not None:
            lazy_repo.reopen()
        executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tripguard-engine")
        service.set_executor(executor)
        app.state.executor = executor
        app.state.repository = service.repository
        app.state.service = service
        try:
            yield
        finally:
            # Drain all pending worker tasks BEFORE closing SQLite connections
            executor.shutdown(wait=True, cancel_futures=True)
            service.set_executor(None)
            if owns_repository:
                service.repository.close()

    app = FastAPI(
        title="TripGuard (行程防崩盾)",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.repository = initial_repo
    app.state.agent_available = False

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    register_exception_handlers(app)
    app.include_router(create_backend_router(service))

    # Late-import agent router hook (docs/architecture.md §4.2)
    try:
        from tripguard.agent.router import create_agent_router
    except ModuleNotFoundError as exc:
        if exc.name not in ("tripguard.agent.router", "tripguard.agent"):
            raise
        app.state.agent_available = False
        register_unavailable_agent_routes(app)
    else:
        app.state.agent_available = True
        app.include_router(create_agent_router(service), prefix="/api/agent")

    # Mount zero-build SPA static files LAST so /api/* routes always take precedence
    spa_dir = frontend_dir if frontend_dir is not None else DEFAULT_FRONTEND_DIR
    if spa_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(spa_dir), html=True), name="frontend")

    return app


def get_app() -> FastAPI:
    """Factory entrypoint for uvicorn --factory."""
    return create_app()


# Module-level ASGI entrypoint (safe lazy SQLite open inside lifespan)
app = create_app()
