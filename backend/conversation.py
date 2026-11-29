from typing import AsyncGenerator, Literal, Optional, Any, Union, cast
import asyncio
import json
from dataclasses import dataclass
from pydantic import BaseModel
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse, JSONResponse

from backend.domain import (
    AgentConfig,
    Message,
    Prompt,
    Thinking,
    ToolCall,
    ApprovalRequest,
    ToolCallResult,
    ToolCallDecision,
    ToolError,
    ToolArguments,
    ToolOutcome,
    ToolProposal,
    ConversationElement,
    stored_element_adapter,
)
from backend.inference import (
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
    registry
)
from backend.tools import FunctionDefinition, RegisteredTool, Tool, ToolContext, run_tool_call, TOOL_REGISTRY
from backend import system

from backend.log_config import get_logger
from backend.database import AsyncConnection, mk_conn
from backend.scheduler import scheduler
from backend.agents import get_agent_by_name
from backend.scopes import resolve_workspace_scopes
from backend.workspaces import get_workspace_name

logger = get_logger(__name__)

router = APIRouter()


class CreateConversationRequest(BaseModel):
    workspace_id: int
    agent_id: Optional[str] = None


class PromptRequest(BaseModel):
    prompt: str
    provider_key: Optional[str] = None
    model_id: Optional[str] = None
    inference_config: dict[str, Any] = {}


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

class StoredMessageRecord(BaseModel):
    id: int
    conversation_id: int
    sequence_id: int
    element: ConversationElement
    created_at: str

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
        self.error: Optional[str] = None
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
                self.error = event.message
            subscribers = list(self.subscribers)
        for queue in subscribers:
            queue.put_nowait(event)

    async def finish(self) -> None:
        async with self.lock:
            if self.status == 'running':
                self.status = 'finished'
            for queue in list(self.subscribers):
                queue.put_nowait(None)
            self.subscribers.clear()

    async def fail(self, message: str) -> None:
        await self.apply_event(GenerationErrorEvent(message=message))
        await self.finish()

    async def cancel(self) -> None:
        async with self.lock:
            self.status = 'cancelled'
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

async def create_conversation(
    conn: AsyncConnection,
    workspace_id: Optional[int],
    agent_id: Optional[str] = None,
    provider_key: Optional[str] = None,
    model_id: Optional[str] = None,
    inference_config: Optional[dict[str, Any]] = None,
) -> int:
    async with conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO conversations (workspace_id, agent_id, provider_key, model_id, inference_config)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id
            """,
            (workspace_id, agent_id, provider_key, model_id, json.dumps(inference_config or {})),
        )
        row = await cur.fetchone()
        if not row:
            raise RuntimeError("Failed to create conversation")
        return row[0]


async def get_conversation_config(conn: AsyncConnection, conv_id: int) -> Optional[dict[str, Any]]:
    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT workspace_id, agent_id, provider_key, model_id, inference_config
            FROM conversations WHERE id = %s
            """,
            (conv_id,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        return {
            'workspace_id': row[0],
            'agent_id': row[1],
            'provider_key': row[2],
            'model_id': row[3],
            'inference_config': row[4] if row[4] else {},
        }


async def update_conversation_model(
    conn: AsyncConnection,
    conv_id: int,
    provider_key: str,
    model_id: str,
    inference_config: dict[str, Any],
) -> None:
    async with conn.cursor() as cur:
        await cur.execute(
            """
            UPDATE conversations
            SET provider_key = %s, model_id = %s, inference_config = %s
            WHERE id = %s
            """,
            (provider_key, model_id, json.dumps(inference_config), conv_id),
        )


async def get_latest_sequence_id(conn: AsyncConnection, conv_id: int) -> Optional[int]:
    async with conn.cursor() as cur:
        await cur.execute("SELECT MAX(sequence_id) FROM messages WHERE conversation_id = %s", (conv_id,))
        row = await cur.fetchone()
        return row[0] if row and row[0] is not None else None

async def _allocate_next_sequence_id(conn: AsyncConnection, conv_id: int) -> int:
    async with conn.cursor() as cur:
        await cur.execute("SELECT id FROM conversations WHERE id = %s", (conv_id,))
        if not await cur.fetchone():
            raise ValueError('conversation not found')
    latest = await get_latest_sequence_id(conn, conv_id)
    return 1 if latest is None else latest + 1

async def insert_message(conn: AsyncConnection, conv_id: int, element: ConversationElement) -> StoredMessageRecord:
    await conn.begin_immediate()
    sequence_id = await _allocate_next_sequence_id(conn, conv_id)
    async with conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO messages (conversation_id, sequence_id, elements, created_at)
            VALUES (%s, %s, %s, CURRENT_TIMESTAMP)
            RETURNING id, created_at
            """,
            (conv_id, sequence_id, json.dumps(element.model_dump()))
        )
        row = await cur.fetchone()
        assert row is not None
        return StoredMessageRecord(
            id=row[0],
            conversation_id=conv_id,
            sequence_id=sequence_id,
            element=element,
            created_at=row[1].isoformat(),
        )

async def get_messages_after(
    conn: AsyncConnection,
    conv_id: int,
    after_sequence_id: Optional[int] = None,
    until_sequence_id: Optional[int] = None,
) -> list[StoredMessageRecord]:
    conditions = ["conversation_id = %s"]
    params: list[Any] = [conv_id]
    if after_sequence_id is not None:
        conditions.append("sequence_id > %s")
        params.append(after_sequence_id)
    if until_sequence_id is not None:
        conditions.append("sequence_id <= %s")
        params.append(until_sequence_id)

    async with conn.cursor() as cur:
        await cur.execute(
            f"""
            SELECT id, conversation_id, sequence_id, elements, created_at
            FROM messages
            WHERE {' AND '.join(conditions)}
            ORDER BY sequence_id ASC
            """,
            params,
        )
        records: list[StoredMessageRecord] = []
        async for row in cur:
            elem_dict = json.loads(row[3]) if isinstance(row[3], str) else row[3]
            parsed = stored_element_adapter.validate_python(elem_dict)
            records.append(StoredMessageRecord(
                id=row[0],
                conversation_id=row[1],
                sequence_id=row[2],
                element=parsed,
                created_at=row[4].isoformat(),
            ))
        return records


async def get_blocking_message_id(conn: AsyncConnection, conv_id: int) -> Optional[int]:
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT blocking_message_id FROM conversations WHERE id = %s",
            (conv_id,)
        )
        row = await cur.fetchone()
        return row[0] if row and row[0] is not None else None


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

async def prepare_and_start_generation(
    prompt: str,
    conversation_id: int,
    provider_key: Optional[str],
    model_id: Optional[str],
    inference_config: dict[str, Any] = {},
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
        existing = active_generations.get(conversation_id)
        if existing is not None and existing.status == 'running':
            raise ActiveGenerationExistsError()
        async with mk_conn() as conn:
            await update_conversation_model(conn, conversation_id, provider_key, model_id, inference_config)
            user_record = await insert_message(conn, conversation_id, Prompt(content=prompt))
            await conn.commit()
        state = ActiveGeneration(conversation_id, user_record.sequence_id)
        active_generations[conversation_id] = state
        state.task = scheduler.schedule(
            lambda: _run_generation_task(state),
            name=f'generation-{conversation_id}',
        ).task
    return conversation_id, user_record

async def get_messages_for_continuation(conv_id: int) -> list[tuple[int, ConversationElement]]:
    ctx: list[tuple[int, ConversationElement]] = []
    async with mk_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT id, elements FROM messages WHERE conversation_id = %s ORDER BY sequence_id ASC", (conv_id,))
            async for row in cur:
                message_id, element = row
                element_dict = json.loads(element) if isinstance(element, str) else element
                parsed = stored_element_adapter.validate_python(element_dict)
                ctx.append((message_id, parsed))
    return ctx


async def _insert_message(conv_id: int, element: ConversationElement) -> StoredMessageRecord:
    async with mk_conn() as conn:
        return await insert_message(conn, conv_id, element)


async def _insert_blocking_tool_call(
    conv_id: int,
    element: ToolCall,
) -> tuple[StoredMessageRecord, StoredMessageRecord]:
    """Persist the tool call, its approval request and the block atomically."""
    async with mk_conn() as conn:
        tool_record = await insert_message(conn, conv_id, element)
        approval_record = await insert_message(
            conn,
            conv_id,
            ApprovalRequest(original_message_id=tool_record.id),
        )
        async with conn.cursor() as cur:
            await cur.execute(
                "UPDATE conversations SET blocking_message_id = %s WHERE id = %s",
                (tool_record.id, conv_id),
            )
        return tool_record, approval_record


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
    inference_config = config['inference_config'] or {}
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
                            result = to_conv_elem(aggregated_element)
                            record = await _insert_message(conv_id, result)
                            messages.append((record.id, result))
                            emitted = True
                            yield ElementFinalized(id=record.id, sequence_id=record.sequence_id)
                            streamed_message = False
                            streamed_thinking = False
                        case FinishedThinking(content=content):
                            if not streamed_thinking and content:
                                emitted = True
                                yield ThinkingChunk(content=content)
                            result = to_conv_elem(aggregated_element)
                            record = await _insert_message(conv_id, result)
                            messages.append((record.id, result))
                            emitted = True
                            yield ElementFinalized(id=record.id, sequence_id=record.sequence_id)
                            streamed_message = False
                            streamed_thinking = False
                        case FinishedToolCall(name=name, parameters=parameters):
                            assert isinstance(aggregated_element, FinishedToolCall)
                            # Once a tool may have run, repeating the attempt
                            # could repeat its external effect.
                            if attempt is not None:
                                attempt.tool_started = True
                            execution = await run_tool_call(name, parameters, tool_context)
                            result_element = ToolCall(
                                name=name,
                                arguments=execution.arguments,
                                outcome=execution.outcome,
                            )
                            # A proposal is what waits for the user; nothing else blocks.
                            if isinstance(execution.outcome, ToolProposal):
                                record, approval_record = await _insert_blocking_tool_call(conv_id, result_element)
                                emitted = True
                                yield ToolCallEvent(
                                    name=name,
                                    arguments=execution.arguments,
                                    outcome=execution.outcome,
                                )
                                messages.append((record.id, result_element))
                                yield ElementFinalized(id=record.id, sequence_id=record.sequence_id)
                                approval_element = ApprovalRequest(original_message_id=record.id)
                                messages.append((approval_record.id, approval_element))
                                yield ApprovalRequestEvent(original_message_id=record.id)
                                yield ElementFinalized(id=approval_record.id, sequence_id=approval_record.sequence_id)
                                streamed_message = False
                                streamed_thinking = False
                                run_next_loop = False
                                aclose = getattr(chat_gen_inner, "aclose", None)
                                if aclose is not None:
                                    await aclose()
                                break
                            else:
                                record = await _insert_message(conv_id, result_element)
                                emitted = True
                                yield ToolCallEvent(
                                    name=name,
                                    arguments=execution.arguments,
                                    outcome=execution.outcome,
                                )
                                messages.append((record.id, result_element))
                                yield ElementFinalized(id=record.id, sequence_id=record.sequence_id)
                                run_next_loop = True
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
        existing = active_generations.get(conv_id)
        if existing is not None and existing.status == 'running':
            raise ActiveGenerationExistsError()
        state = ActiveGeneration(conv_id, latest_sequence_id)
        active_generations[conv_id] = state
        state.task = scheduler.schedule(
            lambda: _run_generation_task(state),
            name=f'generation-{conv_id}',
        ).task
        return state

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

async def get_conversations(
    conn: AsyncConnection,
    workspace_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    async with conn.cursor() as cur:
        if workspace_id is None:
            await cur.execute("SELECT id, title, created_at FROM conversations ORDER BY created_at DESC")
        else:
            await cur.execute(
                "SELECT id, title, created_at FROM conversations WHERE workspace_id = %s ORDER BY created_at DESC",
                (workspace_id,),
            )
        rows = await cur.fetchall()
    return [{'id': r[0], 'title': r[1], 'created_at': r[2].isoformat()} for r in rows]

async def get_conversation_details(conn: AsyncConnection, conv_id: int) -> Optional[dict[str, Any]]:
    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT c.id, c.title, c.created_at, c.blocking_message_id, c.workspace_id,
                   w.name, c.provider_key, c.model_id, c.agent_id, c.inference_config
            FROM conversations c
            LEFT JOIN workspaces w ON w.id = c.workspace_id
            WHERE c.id = %s
            """,
            (conv_id,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        await cur.execute("SELECT id, sequence_id, elements, created_at FROM messages WHERE conversation_id = %s ORDER BY sequence_id ASC", (conv_id,))
        messages = []
        async for r in cur:
            elem_dict = json.loads(r[2]) if isinstance(r[2], str) else r[2]
            parsed = stored_element_adapter.validate_python(elem_dict)
            messages.append({
                'id': r[0],
                'sequence_id': r[1],
                'element': parsed.model_dump(),
                'created_at': r[3].isoformat(),
            })
        return {
            'id': row[0],
            'title': row[1],
            'created_at': row[2].isoformat(),
            'blocking_message_id': row[3],
            'workspace_id': row[4],
            'workspace_name': row[5],
            'provider_key': row[6],
            'model_id': row[7],
            'agent_id': row[8],
            'inference_config': row[9] if row[9] else {},
            'messages': messages
        }

async def decide_tool_call(conv_id: int, msg_id: int, decision: Literal['approve', 'reject'], comment: str = "") -> Optional[ToolOutcome]:
    """Returns the outcome on approve, None on reject."""
    async with mk_conn() as conn:
        await conn.begin_immediate()
        async with conn.cursor() as cur:
            await cur.execute(
                'SELECT messages.elements, conversations.blocking_message_id '
                'FROM messages JOIN conversations ON conversations.id = messages.conversation_id '
                'WHERE messages.id = %s AND messages.conversation_id = %s',
                (msg_id, conv_id),
            )
            row = await cur.fetchone()
            if not row:
                raise ValueError('message not found')
        
            elem_dict, blocking_message_id = row
            if blocking_message_id != msg_id:
                # Approving twice (or approving a stale message after reload)
                # must not execute the same privileged tool again.
                raise ValueError('tool call is not the current blocking message')

            elem = stored_element_adapter.validate_python(
                json.loads(elem_dict) if isinstance(elem_dict, str) else elem_dict
            )
            if decision == 'approve' and not isinstance(elem, ToolCall):
                raise ValueError('original message is not a tool call')

            # Atomic gate: exactly one caller clears the block. Everyone else
            # sees no row and gets a ValueError instead of executing the tool.
            await cur.execute(
                'UPDATE conversations SET blocking_message_id = NULL '
                'WHERE id = %s AND blocking_message_id = %s RETURNING id',
                (conv_id, msg_id),
            )
            if await cur.fetchone() is None:
                raise ValueError('tool call is not the current blocking message')

            decision_elem = ToolCallDecision(
                decision=decision,
                original_message_id=msg_id,
                comment=comment or "",
            )
            await insert_message(conn, conv_id, decision_elem)

    if decision == 'reject':
        return None

    assert isinstance(elem, ToolCall)
    async with mk_conn() as config_conn:
        config = await get_conversation_config(config_conn, conv_id)
    if config is None:
        raise ValueError('conversation not found')
    workspace_id = config['workspace_id']
    if workspace_id is None:
        raise ValueError('conversation has no workspace')
    scopes = await resolve_workspace_scopes(workspace_id)
    agent = await get_agent_by_name(config['agent_id']) if config['agent_id'] else None
    interrupted: BaseException | None = None
    outcome: ToolOutcome
    try:
        execution = await run_tool_call(
            elem.name,
            elem.arguments,
            ToolContext(
                conversation_id=conv_id,
                workspace_id=workspace_id,
                privileged=True,
                scopes=scopes,
                agent=agent,
            ),
        )
        outcome = execution.outcome
    except BaseException as exc:
        outcome = ToolError(message=f"Tool execution failed: {exc}")
        if isinstance(exc, Exception):
            logger.exception("Tool execution failed for conversation %s", conv_id)
        else:
            logger.warning("Tool execution interrupted for conversation %s: %s", conv_id, exc)
            interrupted = exc

    async with mk_conn() as conn:
        await insert_message(
            conn,
            conv_id,
            ToolCallResult(original_message_id=msg_id, outcome=outcome),
        )

    if interrupted is not None:
        raise interrupted
    return outcome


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


async def delete_conversation(conv_id: int) -> bool:
    await cancel_generation(conv_id)
    async with mk_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute("DELETE FROM conversations WHERE id = %s RETURNING id", (conv_id,))
            if not await cur.fetchone():
                return False
    system.remove_sandbox(conv_id)
    return True

@router.post('/api/conversations')
async def create_conversation_endpoint(payload: CreateConversationRequest):
    from backend.workspaces import get_workspace
    workspace = await get_workspace(payload.workspace_id)
    if workspace is None:
        return JSONResponse(status_code=400, content={'error': 'workspace not found'})
    if payload.agent_id is not None:
        agent = await get_agent_by_name(payload.agent_id)
        if agent is None:
            return JSONResponse(status_code=400, content={'error': 'agent not found'})
    async with mk_conn() as conn:
        conv_id = await create_conversation(conn, payload.workspace_id, payload.agent_id)
        await conn.commit()
        details = await get_conversation_details(conn, conv_id)
    assert details is not None
    return JSONResponse(content=details, status_code=201)


@router.post('/api/conversations/{conv_id}/prompt')
async def prompt_model(conv_id: int, payload: PromptRequest):
    try:
        _, user_record = await prepare_and_start_generation(
            payload.prompt,
            conv_id,
            provider_key=payload.provider_key,
            model_id=payload.model_id,
            inference_config=payload.inference_config,
        )
    except ConversationBlockedError as e:
        return JSONResponse(
            status_code=403,
            content={"error": "Action required", "blocking_message_id": e.blocking_message_id}
        )
    except ActiveGenerationExistsError:
        return JSONResponse(status_code=409, content={"error": "conversation is already generating"})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    async def stream():
        async for event in stream_conversation_events(conv_id, user_record.sequence_id):
            yield serialize_ndjson_event(event)

    return StreamingResponse(
        stream(),
        media_type='application/x-ndjson', headers={'X-Conversation-ID': str(conv_id)}
    )


@router.get('/api/conversations')
async def list_conversations(workspace_id: Optional[int] = None):
    async with mk_conn() as conn:
        conversations = await get_conversations(conn, workspace_id=workspace_id)
    return JSONResponse(content=conversations)

@router.get('/api/conversations/{conv_id}')
async def get_conversation(conv_id: int):
    async with mk_conn() as conn:
        details = await get_conversation_details(conn, conv_id)
    if not details:
        return JSONResponse(status_code=404, content={'error': 'Not found'})
    return JSONResponse(content=details)

@router.get('/api/conversations/{conv_id}/stream')
async def stream_conversation_endpoint(conv_id: int, after_sequence_id: Optional[int] = None):
    # No existence check: an unknown conversation simply has nothing to replay.
    async def stream():
        async for event in stream_conversation_events(conv_id, after_sequence_id):
            yield serialize_ndjson_event(event)

    return StreamingResponse(
        stream(),
        media_type='application/x-ndjson', headers={'X-Conversation-ID': str(conv_id)}
    )

@router.post('/api/conversations/{conv_id}/cancel')
async def cancel_conversation_endpoint(conv_id: int):
    if not await cancel_generation(conv_id):
        return JSONResponse(status_code=409, content={'error': 'conversation is not generating'})
    return JSONResponse(content={'status': 'cancelled', 'id': conv_id})


@router.delete('/api/conversations/{conv_id}')
async def delete_conversation_endpoint(conv_id: int):
    try:
        success = await delete_conversation(conv_id)
        if not success:
            return JSONResponse(status_code=404, content={'error': 'Conversation not found'})
        return JSONResponse(content={'status': 'deleted', 'id': conv_id})
    except Exception as e:
        return JSONResponse(status_code=500, content={'error': str(e)})


@router.post('/api/conversations/{conv_id}/tool_calls/{msg_id}/decide')
async def decide_tool_call_endpoint(conv_id: int, msg_id: int, request: Request):
    payload = await request.json()
    decision = payload.get('decision')
    comment = payload.get('comment')
    if decision not in {'approve', 'reject'}:
        return JSONResponse(status_code=400, content={'error': 'invalid decision'})

    try:
        outcome = await decide_tool_call(conv_id, msg_id, decision, comment=comment or "")
        return JSONResponse(content={
            'status': 'success',
            'executed': outcome is not None,
            'result': outcome.model_dump() if outcome is not None else None,
        })
    except ValueError as e:
        return JSONResponse(status_code=400, content={'error': str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={'error': str(e)})


@router.post('/api/conversations/{conv_id}/continue')
async def continue_conversation_endpoint(conv_id: int):
    async with mk_conn() as conn:
        blocking_message_id = await get_blocking_message_id(conn, conv_id)
        if blocking_message_id is not None:
            return JSONResponse(
                status_code=403,
                content={"error": "Action required", "blocking_message_id": blocking_message_id}
            )
        after_sequence_id = await get_latest_sequence_id(conn, conv_id)

    try:
        await start_generation(conv_id)
    except ActiveGenerationExistsError:
        return JSONResponse(status_code=409, content={'error': 'conversation is already generating'})
    except ValueError as e:
        return JSONResponse(status_code=400, content={'error': str(e)})

    async def stream():
        async for event in stream_conversation_events(conv_id, after_sequence_id):
            yield serialize_ndjson_event(event)

    return StreamingResponse(
        stream(),
        media_type='application/x-ndjson', headers={'X-Conversation-ID': str(conv_id)}
    )
