import argparse
import asyncio
import logging
import os
import shlex
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from huggingface_hub import get_token
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.tools.base import Tool

from ml_intern_mcp import __version__
from ml_intern_mcp.cache import ResultCache
from ml_intern_mcp.compute.backend import Backend
from ml_intern_mcp.compute.hf_jobs import HfJobsBackend
from ml_intern_mcp.compute.local import LocalBackend
from ml_intern_mcp.compute.service import ComputeService
from ml_intern_mcp.compute.skypilot import SkyPilotBackend
from ml_intern_mcp.compute.store import JobStore
from ml_intern_mcp.compute.tools import register_compute_tools
from ml_intern_mcp.config import ConfigError, ServerConfig, config_path, load_config
from ml_intern_mcp.paths import cache_dir, data_dir
from ml_intern_mcp.research import ensure_github_token, load_api_search_spec, research_tools

INSTRUCTIONS = "Research and GPU compute tools for machine learning work."
CACHE_TTL_SECONDS = 6 * 3600
RECONCILE_SECONDS = 2.0
DEFAULT_RUNNER = "uv run --script"

logger = logging.getLogger(__name__)


async def reconcile_forever(service: ComputeService, interval: float = RECONCILE_SECONDS) -> None:
    """Reconciles the jobs every interval; an error is logged and the next round runs anyway."""
    while True:
        try:
            await asyncio.to_thread(service.reconcile)
        except Exception:
            logger.exception("could not reconcile the jobs")
        await asyncio.sleep(interval)


def _lifespan(service: ComputeService | None):
    @asynccontextmanager
    async def lifespan(_server: MCPServer) -> AsyncIterator[None]:
        if service is None:
            yield None
            return

        async def write_catalog() -> None:
            try:
                await asyncio.to_thread(service.hardware)
            except Exception:
                logger.warning("could not read the hardware catalog", exc_info=True)

        tasks = [
            asyncio.create_task(write_catalog()),
            asyncio.create_task(reconcile_forever(service)),
        ]
        try:
            yield None
        finally:
            for task in tasks:
                task.cancel()

    return lifespan


def build_server(tools: list[Tool], service: ComputeService | None = None) -> MCPServer:
    server = MCPServer(
        name="ml-intern",
        version=__version__,
        instructions=INSTRUCTIONS,
        tools=tools,
        lifespan=_lifespan(service),
    )

    @server.tool(description="Return the server name and version.")
    def server_info() -> dict[str, str]:
        return {"name": "ml-intern-mcp", "version": __version__}

    if service is not None:
        register_compute_tools(server, service)
    return server


def build_backends(store: JobStore, config: ServerConfig) -> dict[str, Backend]:
    runner = shlex.split(os.environ.get("ML_INTERN_JOB_RUNNER", DEFAULT_RUNNER))
    backends: dict[str, Backend] = {"local": LocalBackend(store, runner)}
    if config.hf_jobs is not None:
        backends["hf_jobs"] = HfJobsBackend(store, config.hf_jobs)
    if config.skypilot is not None:
        backends["skypilot"] = SkyPilotBackend(store, config.skypilot, hf_token=get_token)
    return backends


def build_compute_service(config: ServerConfig) -> ComputeService:
    store = JobStore(data_dir())
    return ComputeService(store, build_backends(store, config))


def main() -> None:
    parser = argparse.ArgumentParser(prog="ml-intern-mcp")
    parser.add_argument("--fresh", action="store_true", help="clear the result cache on start")
    parser.add_argument("--no-cache", action="store_true", help="disable the result cache")
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        config = load_config(config_path())
    except ConfigError as error:
        parser.error(str(error))

    root = cache_dir() / "results"
    if args.fresh:
        shutil.rmtree(root, ignore_errors=True)
    cache = ResultCache(root, CACHE_TTL_SECONDS, enabled=not args.no_cache)

    ensure_github_token()
    api_search_spec = asyncio.run(load_api_search_spec())
    service = build_compute_service(config)
    service.reconcile()
    build_server(research_tools(cache, api_search_spec), service).run()
