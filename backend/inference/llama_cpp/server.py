import asyncio
from dataclasses import dataclass
import httpx
import openai
from typing import Any, AsyncIterator, Optional

import backend.inference.managed_processes as mp
from backend.inference.engine import ChatContext, InferenceProvider, Model, StreamingElement, FinishedElement, InferenceParam, InferenceParamType
from backend.inference.managed_processes import get_free_port
from .gguf_cache import list_cached_models
from .launch import SERVER_ARGS
from backend.inference.openai_chat import stream_events, _to_oai_messages, _to_oai_tools
from backend.log_config import get_logger

logger = get_logger(__name__)


@dataclass
class ModelServer:
    port: str
    client: openai.AsyncOpenAI


class LlamaCppServerProvider(InferenceProvider):

    def __init__(self) -> None:
        self._model_servers: dict[tuple[Optional[int], str], ModelServer] = {}
        self._creation_lock = asyncio.Lock()

    async def _get_or_start_server(self, model_id: str, n_ctx: Optional[int]) -> ModelServer:
        key = (n_ctx, model_id)
        server = self._model_servers.get(key)
        if server is not None:
            try:
                await mp.wait_server_ready(server.port)
                return server
            except RuntimeError:
                async with self._creation_lock:
                    if self._model_servers.get(key) is server:
                        self._model_servers.pop(key, None)

        async with self._creation_lock:
            server = self._model_servers.get(key)
            if server is None:
                port = str(get_free_port())
                endpoint = f'http://localhost:{port}'
                client = openai.AsyncOpenAI(api_key='dummy', base_url=endpoint)
                server = ModelServer(port=port, client=client)
                self._model_servers[key] = server

        args = ["--jinja", "-hf", model_id, *SERVER_ARGS]
        if n_ctx is not None:
            args += ["--ctx-size", str(n_ctx)]
        cmd = ["llama-server", "--port", server.port] + args

        async def _check() -> bool:
            async with httpx.AsyncClient(timeout=1.0) as client:
                resp = await client.get(f"http://localhost:{server.port}/v1/models")
                return resp.status_code in (200, 401)

        try:
            await mp.ensure_server_started(
                server.port, "llama.cpp", model_id, cmd, readiness_check=_check
            )
        except BaseException:
            async with self._creation_lock:
                if self._model_servers.get(key) is server:
                    self._model_servers.pop(key, None)
            raise
        return server

    async def run_chat_completion_stream(
        self,
        model_id: str,
        inference_config: dict[str, Any],
        context: ChatContext,
    ) -> AsyncIterator[tuple[Optional[StreamingElement], Optional[FinishedElement]]]:
        n_ctx: Optional[int] = inference_config.get('n_ctx')
        temperature: Optional[float] = inference_config.get('temperature')
        server = await self._get_or_start_server(model_id, n_ctx)
        async with mp.track_server_activity(server.port):
            raw_stream = await server.client.chat.completions.create(
                model=model_id,
                messages=_to_oai_messages(context),
                reasoning_effort='high',
                temperature=temperature,
                stream=True,
                tools=_to_oai_tools(context.tools),
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "preserve_thinking": True
                    }
                }
            )
            async for event in stream_events(raw_stream):
                yield event

    async def list_models(self) -> list[Model]:
        aliases = list_cached_models()
        return [
            Model(id=alias, created=0, owned_by='huggingface')
            for alias in aliases
        ]

    def get_inference_params(self) -> list[InferenceParam]:
        return [
            InferenceParam(
                name="n_ctx",
                type=InferenceParamType.INT,
                default=None,
                min=512,
                max=262144,
                step=512,
                description="Context window size in tokens",
            ),
            InferenceParam(
                name="temperature",
                type=InferenceParamType.FLOAT,
                default=None,
                min=0.0,
                max=2.0,
                step=0.05,
                description="Sampling temperature",
            ),
        ]
