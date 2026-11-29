import datetime
from typing import Any, AsyncIterator, Optional, cast

import openai
from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
from openai.types.chat.chat_completion_tool_union_param import ChatCompletionToolUnionParam
from openai.types.shared_params.function_definition import FunctionDefinition

from backend.inference.engine import (
    StreamingMessage,
    StreamingThinking,
    StreamingToolCall,
    StreamingElement,
    FinishedMessage,
    FinishedThinking,
    FinishedToolCall,
    FinishedElement,
    EmptyCompletionError,
    ChatContext,
    InferenceProvider,
    InferenceParam,
    InferenceParamType,
    Model,
)

from backend.domain import (
    ApplyPatchSuccess,
    BashSuccess,
    Message,
    Prompt,
    ReplaceFileSuccess,
    SearchSuccess,
    SpawnAgentSuccess,
    Thinking,
    ToolArguments,
    ToolCall,
    ApprovalRequest,
    ToolCallResult,
    ToolCallDecision,
    ToolError,
    ToolOutcome,
    ToolProposal,
    InferenceProviderConfig,
)
from backend.log_config import get_logger
from backend.tools import RegisteredTool

logger = get_logger(__name__)

ENVIRONMENT_PROMPT = """## Environment
- You work in a Linux sandbox built with bubblewrap (bwrap). Shell commands
  run as `bash -c` and return stdout, stderr and the exit code.
- /workspace is your own space: fully available, shared across conversations,
  not user-facing.
- /sandbox is writable scratch space for this conversation only.
- /tmp is ephemeral; it is cleared between commands.
- Repositories are mounted read-only under /repositories. To change a file,
  write the new content or a patch under /workspace and call replace_file or
  apply_patch; the user approves the change before it is applied.
- Only these system paths are available: /usr, /lib, /lib64, /bin, /proc, /dev.
- The host filesystem, including /home, is not visible.
- There is no network access, no GPU, no audio and no access to other host devices.
- Only system-installed binaries are available; you cannot install packages."""

def _build_system_prompt(context: ChatContext, today: Optional[datetime.date] = None) -> str:
    current_date = today or datetime.date.today()
    sections = [f"Current date: {current_date.isoformat()}", ENVIRONMENT_PROMPT]

    if context.workspace_name:
        sections.append(
            f'## Workspace\n'
            f'- You work in the workspace "{context.workspace_name}".\n'
            '- At the start of a conversation, inspect /workspace for earlier '
            'notes and artifacts.'
        )

    if context.scopes:
        repositories: list[str] = []
        for scope in context.scopes:
            status = "indexed" if scope.index_enabled else "not indexed"
            repositories.append(f"- /repositories/{scope.internal_name} ({status})")
        sections.append("Available repositories:\n" + "\n".join(repositories))
    else:
        sections.append("Available repositories:\n- none; this workspace has no sources")

    if context.instructions and context.instructions.strip():
        sections.append(f"Agent instructions:\n{context.instructions.strip()}")

    return "\n\n".join(sections)


def _tool_message(call_id: object, content: str) -> ChatCompletionMessageParam:
    return {'role': 'tool', 'tool_call_id': str(call_id), 'content': content}


def _render_arguments(arguments: Optional[ToolArguments]) -> str:
    return arguments.model_dump_json() if arguments else '{}'


def _render_outcome(outcome: ToolOutcome) -> str:
    match outcome:
        case BashSuccess(returncode=returncode, stdout=stdout, stderr=stderr):
            status = 'did not start' if returncode is None else str(returncode)
            lines = [f'exit code: {status}']
            for label, text in (('stdout', stdout), ('stderr', stderr)):
                if text.strip():
                    lines += [f'{label}:', text.rstrip('\n')]
            return '\n'.join(lines)
        case SearchSuccess(results=results):
            if not results:
                return 'No documents matched.'
            return '\n\n'.join(
                f'{rank}. {hit.file_path} (chunk {hit.chunk_index}, distance {hit.cosine_distance:.2f})'
                f'\n{hit.text}'
                for rank, hit in enumerate(results, start=1)
            )
        case SpawnAgentSuccess(response=response, blocked=blocked):
            if blocked:
                return 'The spawned agent is waiting for user approval and has no answer yet.'
            return response.strip() or 'The spawned agent returned no message.'
        case ReplaceFileSuccess():
            return 'File replaced.'
        case ApplyPatchSuccess():
            return 'Patch applied.'
        case ToolError(message=message):
            return f'Error: {message}'
        case ToolProposal(diff=diff):
            return diff


def _to_oai_messages(
    context: ChatContext,
    include_reasoning_content: bool = True,
) -> list[ChatCompletionMessageParam]:
    result: list[ChatCompletionMessageParam] = []
    system_content = _build_system_prompt(context)
    logger.debug(
        "Built system prompt for workspace=%r with %d repository scopes and agent instructions=%s",
        context.workspace_name,
        len(context.scopes),
        bool(context.instructions and context.instructions.strip()),
    )
    result.append({'role': 'system', 'content': system_content})

    pending_thinking: Optional[str] = None

    blocked_ids = {
        element.original_message_id
        for _, element in context.messages
        if isinstance(element, ApprovalRequest)
    }

    for message_id, element in context.messages:
        match element:
            case Prompt():
                # A prompt opens a new turn: thinking with nothing after it in
                # the previous turn does not belong to this conversation.
                pending_thinking = None
                result.append({'role': 'user', 'content': element.content})

            case Thinking():
                pending_thinking = element.content

            case Message():
                msg: dict[str, object] = {'role': 'assistant', 'content': element.content}
                if pending_thinking is not None:
                    if include_reasoning_content:
                        msg['reasoning_content'] = pending_thinking
                    pending_thinking = None
                    logger.debug("Added thinking: %s", msg)
                result.append(cast(ChatCompletionMessageParam, msg))

            case ToolCall():
                tc: dict[str, object] = {
                    'role': 'assistant',
                    'tool_calls': [{
                        'id': str(message_id),
                        'type': 'function',
                        'function': {
                            'name': element.name,
                            'arguments': _render_arguments(element.arguments),
                        },
                    }]
                }
                if pending_thinking is not None:
                    if include_reasoning_content:
                        tc['reasoning_content'] = pending_thinking
                        tc['content'] = ''
                    pending_thinking = None
                result.append(cast(ChatCompletionMessageParam, tc))
                if message_id not in blocked_ids:
                    result.append(_tool_message(message_id, _render_outcome(element.outcome)))

            case ApprovalRequest():
                pass

            case ToolCallResult():
                pending_thinking = None  # drop trailing thinking, defensive
                result.append(_tool_message(element.original_message_id, _render_outcome(element.outcome)))

            case ToolCallDecision():
                if element.decision == 'reject':
                    pending_thinking = None  # drop trailing thinking, defensive
                    comment_text = element.comment
                    if comment_text:
                        content = f"User rejected this tool call with comment: {comment_text}".strip()
                    else:
                        content = "User rejected this tool call"
                    result.append(_tool_message(element.original_message_id, content))
                else:
                    # approve decisions: explicitly ignored, drop pending thinking if any
                    pending_thinking = None

    # trailing thinking with no following element is silently dropped
    return result

def _to_oai_tools(tools: list[RegisteredTool]) -> list[ChatCompletionToolUnionParam]:
    return [{"type": "function", "function": cast(FunctionDefinition, t["schema"])} for t in tools]

class DeltaProcessor:
    def __init__(self) -> None:
        self.buffered_element: Optional[StreamingElement] = None
        self.tool_calls: dict[int, tuple[Optional[str], str]] = {}
        self.finish_reason: Optional[str] = None
        self.has_content = False
        self.has_thinking = False
        self.has_tool_call = False
        self.has_reasoning_details = False

    def _finalize_buffered(self) -> Optional[FinishedElement]:
        element = self.buffered_element
        self.buffered_element = None
        if element is None:
            return None
        match element:
            case StreamingMessage(content=c):
                # Providers commonly send an empty (or whitespace-only) content
                # delta next to tool calls. Persisting it would store an empty
                # assistant message in the middle of the conversation.
                if not c.strip():
                    return None
                return FinishedMessage(content=c)
            case StreamingThinking(content=c):
                return FinishedThinking(content=c)
            case StreamingToolCall(name=n, parameters=p):
                if n is None:
                    return None
                return FinishedToolCall(name=n, parameters=p or "")
        return None

    def _finalize_tool_calls(self) -> list[FinishedElement]:
        elements: list[FinishedElement] = []
        for index in sorted(self.tool_calls):
            name, arguments = self.tool_calls[index]
            if name is None:
                logger.warning("Dropping tool call without a name")
                continue
            elements.append(FinishedToolCall(name=name, parameters=arguments))
        self.tool_calls.clear()
        if elements:
            self.has_tool_call = True
        return elements

    def process(self, chunk: ChatCompletionChunk) -> tuple[Optional[StreamingElement], list[FinishedElement]]:
        if not chunk.choices:
            return None, []
        choice = chunk.choices[0]
        if choice.finish_reason is not None:
            self.finish_reason = choice.finish_reason

        delta = choice.delta
        finalized: list[FinishedElement] = []

        if delta.tool_calls:
            buffered = self._finalize_buffered()
            if buffered is not None:
                finalized.append(buffered)
            for call in delta.tool_calls:
                index = getattr(call, 'index', 0)
                if index is None:
                    index = 0
                name, arguments = self.tool_calls.get(index, (None, ""))
                function = getattr(call, 'function', None)
                if function is not None:
                    if function.name:
                        name = function.name
                    arguments += function.arguments or ""
                self.tool_calls[index] = (name, arguments)

        new_elem: Optional[StreamingElement] = None
        content = delta.content
        # OpenRouter streams reasoning as `reasoning`; native DeepSeek/Kimi use
        # `reasoning_content`, and some hosts use `reasoning_text`.
        # Structured `reasoning_details` is not carried.
        reasoning = getattr(delta, 'reasoning_content', None)
        if not reasoning:
            reasoning = getattr(delta, 'reasoning', None)
        if not reasoning:
            reasoning = getattr(delta, 'reasoning_text', None)
        if getattr(delta, 'reasoning_details', None):
            self.has_reasoning_details = True
        if content is not None and (content != "" or reasoning is None):
            new_elem = StreamingMessage(content)
            if content.strip():
                self.has_content = True
        elif reasoning is not None:
            new_elem = StreamingThinking(reasoning)
            if reasoning:
                self.has_thinking = True

        if new_elem is not None and self.tool_calls:
            finalized.extend(self._finalize_tool_calls())

        if new_elem is not None:
            match (self.buffered_element, new_elem):
                case (None, elem):
                    self.buffered_element = elem
                case (StreamingMessage(c1), StreamingMessage(c2)):
                    self.buffered_element = StreamingMessage(c1 + c2)
                case (StreamingThinking(c1), StreamingThinking(c2)):
                    self.buffered_element = StreamingThinking(c1 + c2)
                case _:
                    buffered = self._finalize_buffered()
                    if buffered is not None:
                        finalized.append(buffered)
                    self.buffered_element = new_elem
        return new_elem, finalized

    def flush(self) -> list[FinishedElement]:
        elements: list[FinishedElement] = []
        buffered = self._finalize_buffered()
        if buffered is not None:
            elements.append(buffered)
        elements.extend(self._finalize_tool_calls())
        return elements


async def stream_events(
    raw_stream: AsyncIterator[ChatCompletionChunk],
) -> AsyncIterator[tuple[Optional[StreamingElement], Optional[FinishedElement]]]:
    processor = DeltaProcessor()
    async for chunk in raw_stream:
        streaming, finished = processor.process(chunk)
        for element in finished:
            yield None, element
        if streaming is not None:
            yield streaming, None

    if processor.has_reasoning_details:
        logger.debug(
            "Ignoring reasoning_details from provider; only text reasoning is persisted"
        )

    finalized = processor.flush()
    truncated = processor.finish_reason in ('length', 'content_filter')
    if truncated:
        finalized = [element for element in finalized if not isinstance(element, FinishedToolCall)]
    # Reject an empty stop before yielding a whitespace-only finalized message,
    # which would otherwise be persisted as an empty assistant message. A pure
    # empty stop has no finalized elements; the retry in conversation handles it.
    # The processor tracks elements that were already finalized mid-stream, so a
    # tool call that came before an empty final delta still counts as output.
    if processor.finish_reason == 'stop' and not processor.has_content and not processor.has_tool_call:
        if not processor.has_thinking:
            raise EmptyCompletionError("Provider returned an empty completion")
    for element in finalized:
        yield None, element
    if truncated:
        raise ValueError(f"Provider stopped with finish_reason={processor.finish_reason}")


class OpenAICompatibleProvider(InferenceProvider):
    def __init__(
        self,
        config: InferenceProviderConfig,
        client: Optional[openai.AsyncOpenAI] = None,
    ) -> None:
        self.config = config
        self._client = client
        self._models_without_reasoning: set[str] = set()

    @property
    def client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            self._client = openai.AsyncOpenAI(
                api_key=self.config.api_key or "dummy",
                base_url=self.config.base_url,
                timeout=self.config.timeout_seconds,
                max_retries=0,
                default_headers=self.config.headers or None,
            )
        return self._client

    async def run_chat_completion_stream(
        self,
        model_id: str,
        inference_config: dict[str, Any],
        context: ChatContext,
    ) -> AsyncIterator[tuple[Optional[StreamingElement], Optional[FinishedElement]]]:
        include_reasoning = (
            self.config.include_reasoning_content
            and model_id not in self._models_without_reasoning
        )
        params: dict[str, Any] = {
            "model": model_id,
            "messages": _to_oai_messages(
                context,
                include_reasoning_content=include_reasoning,
            ),
            "stream": True,
        }
        if context.tools:
            params["tools"] = _to_oai_tools(context.tools)
            params["parallel_tool_calls"] = False
        temperature = inference_config.get("temperature")
        if temperature is not None:
            params["temperature"] = temperature
        if self.config.extra_body:
            params["extra_body"] = self.config.extra_body

        try:
            raw_stream = await self.client.chat.completions.create(**params)
        except openai.BadRequestError as exc:
            # Some OpenAI-compatible providers forward reasoning_content as an
            # assistant prefix and reject it (for example Mistral via
            # OpenRouter: "Assistant message prefix is not enabled"). Retry
            # once without the optional reasoning payload.
            message = str(exc).lower()
            rejected_reasoning = (
                "assistant message prefix is not enabled" in message
                or "reasoning_content" in message
            )
            if include_reasoning and rejected_reasoning:
                # Remember the capability per model: retrying on every tool
                # round would double the request volume for this model.
                self._models_without_reasoning.add(model_id)
                logger.info("Model %s rejected reasoning_content; retrying without it", model_id)
                params["messages"] = _to_oai_messages(context, include_reasoning_content=False)
                raw_stream = await self.client.chat.completions.create(**params)
            else:
                raise
        async for event in stream_events(raw_stream):
            yield event

    async def list_models(self) -> list[Model]:
        try:
            page = await self.client.models.list()
            models = [
                Model(
                    id=model.id,
                    created=getattr(model, "created", 0) or 0,
                    owned_by=getattr(model, "owned_by", self.config.key) or self.config.key,
                )
                for model in page.data
            ]
            if models:
                return models
        except Exception as exc:
            logger.warning("Failed to list models for provider %s: %s", self.config.key, exc)
        return [Model(id=model, created=0, owned_by=self.config.key) for model in self.config.models]

    def get_inference_params(self) -> list[InferenceParam]:
        return [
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
