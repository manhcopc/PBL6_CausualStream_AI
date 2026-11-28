import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.internal.routes import router
from app.api.v1.routes import router as streaming_router
from app.core.config import get_settings
from app.core.errors import ServiceError, service_error_handler
from app.inference.providers import OpenAIInferenceProvider, build_provider
from app.sessions.manager import InferenceSessionManager
from app.streaming.manager import StreamingManager

settings = get_settings()
logging.basicConfig(level=settings.log_level.upper())
logger = logging.getLogger(__name__)
provider = build_provider(settings)
manager = InferenceSessionManager(provider, settings)
streaming_manager = StreamingManager(settings, provider)
manager.on_provider_change = lambda selected: setattr(streaming_manager, "provider", selected)
manager.before_release = streaming_manager.wait_for_inference
manager.after_expire = streaming_manager.reset


@asynccontextmanager
async def lifespan(_: FastAPI):
    async def cleanup_loop():
        while True:
            await asyncio.sleep(60)
            try:
                await manager.cleanup_expired()
            except Exception:
                logger.exception("AI session cleanup failed")

    cleanup_task = asyncio.create_task(cleanup_loop())
    try:
        if isinstance(provider, OpenAIInferenceProvider):
            provider.load()
        # Checkpoints are loaded when the first LIVE session selects a model.
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        if isinstance(provider, OpenAIInferenceProvider):
            await provider.close()

app = FastAPI(
    title="CausalStream AI Inference Service",
    version="0.1.0",
    description=(
        "Internal AI service for CausalStream. Mock mode is deterministic and does not "
        "perform real visual action recognition."
    ),
    lifespan=lifespan,
)
app.add_exception_handler(ServiceError, service_error_handler)
app.include_router(router)
app.include_router(streaming_router)

