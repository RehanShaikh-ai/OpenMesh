from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router as api_router
from src.config import StudioPaths
from src.runtime.manager import StudioManager


def create_app(paths: StudioPaths | None = None) -> FastAPI:
    resolved_paths = paths or StudioPaths.from_env()
    worker_payload_dir = Path(__file__).resolve().parent.parent / "worker_payload"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        mgr = StudioManager(resolved_paths, worker_payload_dir)
        app.state.manager = mgr
        await mgr.start()
        try:
            yield
        finally:
            await mgr.shutdown()

    app = FastAPI(
        title="OpenMesh Studio",
        version="0.1.0",
        docs_url="/api/docs",
        lifespan=lifespan,
    )
    app.include_router(api_router)

    if resolved_paths.frontend_dist_dir.exists():
        assets_dir = resolved_paths.frontend_dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="static-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            candidate = resolved_paths.frontend_dist_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(resolved_paths.frontend_dist_dir / "index.html"))

    return app


app = create_app()
