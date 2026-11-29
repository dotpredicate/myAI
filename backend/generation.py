"""Generation state, provider streaming and automatic retry.

A generation is the work behind a conversation: one provider stream at a time,
its ephemeral output buffered for subscribers, and a bounded retry when an
attempt fails before it stored anything or started a tool.
"""

import asyncio
from dataclasses import dataclass
from typing import AsyncGenerator, Literal, Optional, Any, Union, cast

from pydantic import BaseModel

from backend.agents import get_agent_by_name
from backend.conversation_store import (
    StoredMessageRecord,
    get_blocking_message_id,
    get_conversation_config,
    get_latest_sequence_id,
    get_messages_after,
    get_messages_for_continuation,
    insert_blocking_tool_call,
    insert_message,
    insert_message_now,
    update_conversation_model,
)
from backend.database import mk_conn
from backend.domain import (
    AgentConfig,
    ApprovalRequest,
    ConversationElement,
    Message,
    Prompt,
    Thinking,
    ToolArguments,
    ToolCall,
    ToolCallDecision,
    ToolCallResult,
    ToolOutcome,
    ToolProposal,
)
from backend.inference import (
    ChatContext,
    EmptyCompletionError,
    FinishedElement,
    FinishedMessage,
    FinishedThinking,
    FinishedToolCall,
    StreamingElement,
    StreamingMessage,
    StreamingThinking,
    StreamingToolCall,
    registry,
)
from backend.log_config import get_logger
from backend.scheduler import scheduler
from backend.scopes import resolve_workspace_scopes
from backend.tools import (
    FunctionDefinition,
    RegisteredTool,
    Tool,
    ToolContext,
    TOOL_REGISTRY,
    run_tool_call,
)
from backend.workspaces import get_workspace_name

logger = get_logger(__name__)


class PromptChunk(BaseModel):
    type: Literal['prompt'] = 'prompt'
    content: str

class MessageChunk(BaseModel):
    type: Literal['message'] = 'message'
    content: str

class ThinkingChunk(BaseModel):
    type: Literal['thinking'] = 'thinking'
    content: str

class ToolCallEvent(BaseModel):
    type: Literal['tool_call'] = 'tool_call'
    name: str
    arguments: Optional[ToolArguments]
    outcome: ToolOutcome

class ApprovalRequestEvent(BaseModel):
    type: Literal['approval_request'] = 'approval_request'
    original_message_id: int

class ToolCallDecisionEvent(BaseModel):
    type: Literal['tool_call_decision'] = 'tool_call_decision'
    original_message_id: int
    decision: Literal['approve', 'reject']
    comment: Optional[str] = None

class ToolCallResultEvent(BaseModel):
    type: Literal['tool_call_result'] = 'tool_call_result'
    original_message_id: int
    outcome: ToolOutcome

class ElementFinalized(BaseModel):
    type: Literal['finalized'] = 'finalized'
    id: int
    sequence_id: int

class GenerationErrorEvent(BaseModel):
    type: Literal['generation_error'] = 'generation_error'
    message: str

class GenerationRetryEvent(BaseModel):
    type: Literal['generation_retry'] = 'generation_retry'
    attempt: int
    max_attempts: int
    delay_seconds: float
    message: str

StreamEvent = Union[PromptChunk, MessageChunk, ThinkingChunk, ElementFinalized, ToolCallEvent, ApprovalRequestEvent, ToolCallDecisionEvent, ToolCallResultEvent, GenerationErrorEvent, GenerationRetryEvent]


class ConversationBlockedError(Exception):
    def __init__(self, blocking_message_id: int):
        self.blocking_message_id = blocking_message_id

class ActiveGenerationExistsError(Exception):
    pass


class ActiveGeneration:
    def __init__(self, conversation_id: int, last_finalized_sequence_id: Optional[int]) -> None:
        self.conversation_id = conversation_id
        self.task: Optional[asyncio.Task[None]] = None
        self.status: Literal['running', 'finished', 'failed', 'blocked', 'cancelled'] = 'running'
        self.buffered_element: Optional[StreamingElement] = None
        self.pending_events: list[StreamEvent] = []
        self.last_finalized_sequence_id = last_finalized_sequence_id
        self.subscribers: set[asyncio.Queue[Optional[StreamEvent]]] = set()
        self.lock = asyncio.Lock()
        self.last_retry_event: Optional[GenerationRetryEvent] = None

    async def subscribe(self) -> tuple[Optional[int], list[StreamEvent], asyncio.Queue[Optional[StreamEvent]]]:
        queue: asyncio.Queue[Optional[StreamEvent]] = asyncio.Queue()
        async with self.lock:
            boundary_sequence_id = self.last_finalized_sequence_id
            snapshot_events = list(self.pending_events)
            if self.last_retry_event is not None:
                snapshot_events.append(self.last_retry_event)
            if buffer_event := streaming_element_to_stream_event(self.buffered_element):
                snapshot_events.append(buffer_event)
            if self.status == 'running':
                self.subscribers.add(queue)
            else:
                queue.put_nowait(None)
        return boundary_sequence_id, snapshot_events, queue

    async def unsubscribe(self, queue: asyncio.Queue[Optional[StreamEvent]]) -> None:
        async with self.lock:
            self.subscribers.discard(queue)

    async def apply_event(self, event: StreamEvent) -> None:
        async with self.lock:
            if isinstance(event, MessageChunk):
                self.last_retry_event = None
                self.buffered_element = merge_streaming_element(
                    self.buffered_element,
                    StreamingMessage(event.content),
                )
            elif isinstance(event, ThinkingChunk):
                self.last_retry_event = None
                self.buffered_element = merge_streaming_element(
                    self.buffered_element,
                    StreamingThinking(event.content),
                )
            elif isinstance(event, ToolCallEvent):
                self.last_retry_event = None
                self.buffered_element = None
                self.pending_events.append(event)
            elif isinstance(event, ApprovalRequestEvent):
                self.buffered_element = None
                self.pending_events.append(event)
                self.status = 'blocked'
            elif isinstance(event, ToolCallDecisionEvent):
                self.buffered_element = None
                self.pending_events.append(event)
            elif isinstance(event, ToolCallResultEvent):
                self.buffered_element = None
                self.pending_events.append(event)
            elif isinstance(event, ElementFinalized):
                self.last_retry_event = None
                self.buffered_element = None
                self.pending_events.clear()
                self.last_finalized_sequence_id = event.sequence_id
            elif isinstance(event, GenerationRetryEvent):
                # A retry starts a fresh attempt: nothing streamed by the failed
                # one may leak into it, and clients get a notice instead of an
                # error so they can tell the two apart.
                self.buffered_element = None
                self.pending_events.clear()
                self.last_retry_event = event
            elif isinstance(event, GenerationErrorEvent):
                self.status = 'failed'
            subscribers = list(self.subscribers)
        for queue in subscribers:
            queue.put_nowait(event)

    async def finish(self) -> None:
        async with self.lock:
            if self.status == 'running':
                self.status = 'finished'
            self._close_subscribers()

    async def fail(self, message: str) -> None:
        await self.apply_event(GenerationErrorEvent(message=message))
        await self.finish()

    async def cancel(self) -> None:
        async with self.lock:
            self.status = 'cancelled'
            self._close_subscribers()

    def _close_subscribers(self) -> None:
        for queue in list(self.subscribers):
            queue.put_nowait(None)
        self.subscribers.clear()


active_generations: dict[int, ActiveGeneration] = {}
active_generations_lock = asyncio.Lock()

# Attempts after a failure: four retries, then the last error is final.
RETRY_DELAYS_SECONDS: tuple[float, ...] = (1.0, 2.0, 5.0, 15.0)

@dataclass
class GenerationAttempt:
    """What one provider attempt produced, for the automatic-retry gate."""

    tool_started: bool = False
    finalized: bool = False

def to_conv_elem(element: FinishedElement) -> ConversationElement:
    match element:
        case FinishedMessage(content=content):
            return Message(content=content)
        case FinishedThinking(content=content):
            return Thinking(content=content)
        case _:
            raise ValueError(f'Unhandled tool call type {type(element)}')

def merge_streaming_element(current: Optional[StreamingElement], delta: StreamingElement) -> StreamingElement:
    match (current, delta):
        case (StreamingMessage(c1), StreamingMessage(c2)):
            return StreamingMessage(c1 + c2)
        case (StreamingThinking(c1), StreamingThinking(c2)):
            return StreamingThinking(c1 + c2)
        case (StreamingToolCall(n1, p1), StreamingToolCall(n2, p2)):
            return StreamingToolCall(n1 or n2, (p1 or "") + (p2 or ""))
        case _:
            return delta

def streaming_element_to_stream_event(element: Optional[StreamingElement]) -> Optional[StreamEvent]:
    if isinstance(element, StreamingMessage):
        return MessageChunk(content=element.content)
    if isinstance(element, StreamingThinking):
        return ThinkingChunk(content=element.content)
    return None

def stored_record_to_stream_events(record: StoredMessageRecord) -> list[StreamEvent]:
    finalized = ElementFinalized(id=record.id, sequence_id=record.sequence_id)
    events: list[StreamEvent]
    match record.element:
        case Prompt(content=content):
            events = [PromptChunk(content=content)]
        case Message(content=content):
            events = [MessageChunk(content=content)]
        case Thinking(content=content):
            events = [ThinkingChunk(content=content)]
        case ToolCall(name=name, arguments=arguments, outcome=outcome):
            events = [
                ToolCallEvent(
                    name=name,
                    arguments=arguments,
                    outcome=outcome,
                ),
            ]
        case ApprovalRequest(original_message_id=original_message_id):
            events = [
                ApprovalRequestEvent(original_message_id=original_message_id),
            ]
        case ToolCallDecision(original_message_id=original_message_id, decision=decision, comment=comment):
            events = [
                ToolCallDecisionEvent(
                    original_message_id=original_message_id,
                    decision=decision,
                    comment=comment,
                ),
            ]
        case ToolCallResult(original_message_id=original_message_id, outcome=outcome):
            events = [
                ToolCallResultEvent(
                    original_message_id=original_message_id,
                    outcome=outcome,
                ),
            ]
        case _:
            events = []
    return [*events, finalized]

def serialize_ndjson_event(event: StreamEvent) -> str:
    return event.model_dump_json() + '\n'

def _validate_model_choice(provider_key: Optional[str], model_id: Optional[str]) -> tuple[str, str]:
    if not provider_key or not model_id:
        raise ValueError('provider_key and model_id are required')
    try:
        registry.get(provider_key)
    except KeyError as exc:
        raise ValueError(f"Provider '{provider_key}' is not available") from exc
    return provider_key, model_id


def tools_for_agent(agent: Optional[AgentConfig]) -> list[RegisteredTool]:
    """Expose spawn_agent only to agents with an allowlist, with that list in the description."""
    filtered = [tool for tool in TOOL_REGISTRY if tool["name"] != "spawn_agent"]
    if agent is None or not agent.spawnable_agents:
        return filtered
    spawn = next(tool for tool in TOOL_REGISTRY if tool["name"] == "spawn_agent")
    schema = cast(FunctionDefinition, dict(spawn["schema"]))
    schema["description"] = (
        f"{schema['description']} Allowed agents: {', '.join(agent.spawnable_agents)}."
    )
    filtered.append(Tool(
        name=spawn["name"],
        schema=schema,
        input=spawn["input"],
        executor=spawn["executor"],
    ))
    return filtered

def _start_locked(conversation_id: int, boundary_sequence_id: Optional[int]) -> ActiveGeneration:
    """Publish a generation and start its only task; the caller holds the lock."""
    existing = active_generations.get(conversation_id)
    if existing is not None and existing.status == 'running':
        raise ActiveGenerationExistsError()
    state = ActiveGeneration(conversation_id, boundary_sequence_id)
    active_generations[conversation_id] = state
    state.task = scheduler.schedule(
        lambda: _run_generation_task(state),
        name=f'generation-{conversation_id}',
    ).task
    return state


async def prepare_and_start_generation(
    prompt: str,
    conversation_id: int,
    provider_key: Optional[str],
    model_id: Optional[str],
    inference_config: dict[str, Any],
) -> tuple[int, StoredMessageRecord]:
    provider_key, model_id = _validate_model_choice(provider_key, model_id)
    async with mk_conn() as conn:
        blocking_id = await get_blocking_message_id(conn, conversation_id)
        if blocking_id is not None:
            raise ConversationBlockedError(blocking_id)
        config = await get_conversation_config(conn, conversation_id)
        if config is None:
            raise ValueError('conversation not found')

    # The check, the prompt write and publishing the generation share the lock.
    # The state's boundary is the prompt itself, so a client attaching with an
    # older cursor replays the prompt before any part of the reply.
    async with active_generations_lock:
        async with mk_conn() as conn:
            await update_conversation_model(conn, conversation_id, provider_key, model_id, inference_config)
            user_record = await insert_message(conn, conversation_id, Prompt(content=prompt))
            await conn.commit()
        _start_locked(conversation_id, user_record.sequence_id)
    return conversation_id, user_record

@dataclass
class _ToolStep:
    events: list[StreamEvent]
    stored: list[tuple[int, ConversationElement]]
    continue_loop: bool


async def _store_finished_element(
    conv_id: int,
    element: FinishedElement,
    messages: list[tuple[int, ConversationElement]],
) -> StoredMessageRecord:
    result = to_conv_elem(element)
    record = await insert_message_now(conv_id, result)
    messages.append((record.id, result))
    return record


async def _run_finished_tool_call(
    conv_id: int,
    name: str,
    parameters: str,
    tool_context: ToolContext,
    attempt: Optional[GenerationAttempt],
) -> _ToolStep:
    """Run one finished tool call and describe the events it produced."""
    # Once a tool may have run, repeating the attempt could repeat its
    # external effect.
    if attempt is not None:
        attempt.tool_started = True
    execution = await run_tool_call(name, parameters, tool_context)
    result = ToolCall(
        name=name,
        arguments=execution.arguments,
        outcome=execution.outcome,
    )
    tool_event = ToolCallEvent(
        name=name,
        arguments=execution.arguments,
        outcome=execution.outcome,
    )
    # A proposal is what waits for the user; nothing else blocks.
    if isinstance(execution.outcome, ToolProposal):
        record, approval_record = await insert_blocking_tool_call(conv_id, result)
        approval = ApprovalRequest(original_message_id=record.id)
        return _ToolStep(
            events=[
                tool_event,
                ElementFinalized(id=record.id, sequence_id=record.sequence_id),
                ApprovalRequestEvent(original_message_id=record.id),
                ElementFinalized(id=approval_record.id, sequence_id=approval_record.sequence_id),
            ],
            stored=[(record.id, result), (approval_record.id, approval)],
            continue_loop=False,
        )
    record = await insert_message_now(conv_id, result)
    return _ToolStep(
        events=[
            tool_event,
            ElementFinalized(id=record.id, sequence_id=record.sequence_id),
        ],
        stored=[(record.id, result)],
        continue_loop=True,
    )


async def prompt_conversation(
        conv_id: int,
        spawn_depth: int = 0,
        attempt: Optional[GenerationAttempt] = None,
    ) -> AsyncGenerator[StreamEvent, None]:
    async with mk_conn() as conn:
        config = await get_conversation_config(conn, conv_id)
    if config is None:
        raise ValueError('conversation not found')
    provider_key, model_id = _validate_model_choice(config['provider_key'], config['model_id'])
    inference_config = config['inference_config']
    workspace_id = config['workspace_id']
    if workspace_id is None:
        raise ValueError('conversation has no workspace')
    agent_id = config['agent_id']
    agent = await get_agent_by_name(agent_id) if agent_id else None
    workspace_name = await get_workspace_name(workspace_id)
    scopes = await resolve_workspace_scopes(workspace_id)
    functions = tools_for_agent(agent)
    messages = await get_messages_for_continuation(conv_id)
    tool_context = ToolContext(
        conversation_id=conv_id,
        workspace_id=workspace_id,
        scopes=scopes,
        agent=agent,
        spawn_depth=spawn_depth,
    )

    try:
        provider = registry.get(provider_key)
    except KeyError as exc:
        raise ValueError(f"Provider '{provider_key}' is not available") from exc

    run_next_loop = True
    empty_retries = 0
    while run_next_loop:
        chat_context = ChatContext(
            messages=messages,
            scopes=scopes,
            tools=functions,
            instructions=agent.instructions if agent else None,
            workspace_name=workspace_name,
        )
        chat_gen_inner = provider.run_chat_completion_stream(model_id, inference_config, chat_context)
        run_next_loop = False
        emitted = False
        try:
            # A provider may report only the finished element. The stream
            # contract is content before finalized, so remember whether the
            # text already went out as deltas and fill it in otherwise.
            streamed_message = False
            streamed_thinking = False
            async for delta, aggregated_element in chat_gen_inner:
                if delta is not None:
                    if isinstance(delta, StreamingMessage):
                        emitted = True
                        streamed_message = True
                        yield MessageChunk(content=delta.content)
                    elif isinstance(delta, StreamingThinking):
                        emitted = True
                        streamed_thinking = True
                        yield ThinkingChunk(content=delta.content)
                if aggregated_element is not None:
                    match aggregated_element:
                        case FinishedMessage(content=content):
                            if not streamed_message and content:
                                emitted = True
                                yield MessageChunk(content=content)
                            record = await _store_finished_element(
                                conv_id, aggregated_element, messages,
                            )
                            emitted = True
                            yield ElementFinalized(id=record.id, sequence_id=record.sequence_id)
                            streamed_message = False
                            streamed_thinking = False
                        case FinishedThinking(content=content):
                            if not streamed_thinking and content:
                                emitted = True
                                yield ThinkingChunk(content=content)
                            record = await _store_finished_element(
                                conv_id, aggregated_element, messages,
                            )
                            emitted = True
                            yield ElementFinalized(id=record.id, sequence_id=record.sequence_id)
                            streamed_message = False
                            streamed_thinking = False
                        case FinishedToolCall(name=name, parameters=parameters):
                            assert isinstance(aggregated_element, FinishedToolCall)
                            step = await _run_finished_tool_call(
                                conv_id, name, parameters, tool_context, attempt,
                            )
                            messages.extend(step.stored)
                            emitted = True
                            for event in step.events:
                                yield event
                            streamed_message = False
                            streamed_thinking = False
                            if step.continue_loop:
                                run_next_loop = True
                            else:
                                run_next_loop = False
                                aclose = getattr(chat_gen_inner, "aclose", None)
                                if aclose is not None:
                                    await aclose()
                                break
        except EmptyCompletionError:
            # Some providers end a stream with finish_reason=stop and no content
            # or tool call. Retry once, but never repeat a stream that emitted
            # anything: tool execution already happened.
            if empty_retries == 0 and not emitted:
                empty_retries += 1
                logger.warning("Empty completion for conversation %s; retrying once", conv_id)
                run_next_loop = True
                continue
            raise
    logger.info("Stream finished")

async def get_active_generation(conv_id: int) -> Optional[ActiveGeneration]:
    async with active_generations_lock:
        state = active_generations.get(conv_id)
        if state is not None and state.status == 'running':
            return state
        return None

async def _run_generation_attempts(state: ActiveGeneration) -> None:
    attempt_number = 0
    while True:
        attempt = GenerationAttempt()
        try:
            async for event in prompt_conversation(state.conversation_id, attempt=attempt):
                if isinstance(event, ElementFinalized):
                    attempt.finalized = True
                await state.apply_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A tool call or a stored element makes repetition unsafe; the
            # user's prompt is then waiting for a manual continuation.
            retryable = (
                not attempt.tool_started
                and not attempt.finalized
                and attempt_number < len(RETRY_DELAYS_SECONDS)
            )
            if not retryable:
                raise
            delay = RETRY_DELAYS_SECONDS[attempt_number]
            attempt_number += 1
            message = str(exc) or type(exc).__name__
            logger.warning(
                "Generation for conversation %s failed (%s); retrying in %ss",
                state.conversation_id,
                message,
                delay,
            )
            await state.apply_event(GenerationRetryEvent(
                attempt=attempt_number + 1,
                max_attempts=len(RETRY_DELAYS_SECONDS) + 1,
                delay_seconds=delay,
                message=message,
            ))
            await asyncio.sleep(delay)
            continue
        await state.finish()
        return

async def _run_generation_task(
    state: ActiveGeneration,
) -> None:
    try:
        await _run_generation_attempts(state)
    except asyncio.CancelledError:
        await state.cancel()
        raise
    except Exception as exc:
        logger.exception("Generation failed for conversation %s", state.conversation_id)
        await state.fail(str(exc))
    finally:
        async with active_generations_lock:
            if active_generations.get(state.conversation_id) is state:
                active_generations.pop(state.conversation_id, None)

async def start_generation(conv_id: int) -> ActiveGeneration:
    async with mk_conn() as conn:
        config = await get_conversation_config(conn, conv_id)
        if config is None:
            raise ValueError('conversation not found')
        _validate_model_choice(config['provider_key'], config['model_id'])
        latest_sequence_id = await get_latest_sequence_id(conn, conv_id)
    async with active_generations_lock:
        return _start_locked(conv_id, latest_sequence_id)

async def cancel_generation(conv_id: int) -> bool:
    """Stop a running generation while keeping its transcript and workspace."""
    state = await get_active_generation(conv_id)
    if state is None:
        return False

    cancelled = False
    if state.task is not None and not state.task.done():
        state.task.cancel()
        cancelled = True
        try:
            await state.task
        except asyncio.CancelledError:
            pass
    if state.status == 'running':
        await state.cancel()
        cancelled = True
    return cancelled

async def _replay_messages(
    conv_id: int,
    after_sequence_id: Optional[int],
    until_sequence_id: Optional[int],
) -> AsyncGenerator[StreamEvent, None]:
    async with mk_conn() as conn:
        records = await get_messages_after(conn, conv_id, after_sequence_id, until_sequence_id)
    for record in records:
        for event in stored_record_to_stream_events(record):
            yield event


async def stream_conversation_events(
    conv_id: int,
    after_sequence_id: Optional[int] = None,
) -> AsyncGenerator[StreamEvent, None]:
    """Deliver the stored transcript, then what the generation still streams.

    Subscribing before reading the database closes the gap: every record at or
    before the boundary is read from the database, everything after it arrives
    through the queue. The sets do not overlap, so there is nothing to dedupe.
    """
    state = await get_active_generation(conv_id)
    if state is None:
        async for event in _replay_messages(conv_id, after_sequence_id, None):
            yield event
        return

    boundary_sequence_id, snapshot_events, queue = await state.subscribe()
    try:
        async for event in _replay_messages(conv_id, after_sequence_id, boundary_sequence_id):
            yield event
        for event in snapshot_events:
            yield event
        while (queued_event := await queue.get()) is not None:
            yield queued_event
    finally:
        await state.unsubscribe(queue)
