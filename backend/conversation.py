"""HTTP surface for conversations: creation, reads, streaming and deletion."""

from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from backend import system
from backend.agents import get_agent_by_name
from backend.approvals import decide_tool_call
from backend.conversation_store import (
    create_conversation,
    get_blocking_message_id,
    get_latest_sequence_id,
    get_messages_after,
)
from backend.database import AsyncConnection, mk_conn
from backend.generation import (
    ActiveGenerationExistsError,
    ConversationBlockedError,
    cancel_generation,
    prepare_and_start_generation,
    serialize_ndjson_event,
    start_generation,
    stream_conversation_events,
)
from backend.workspaces import get_workspace

router = APIRouter()


class CreateConversationRequest(BaseModel):
    workspace_id: int
    agent_id: Optional[str] = None


class PromptRequest(BaseModel):
    prompt: str
    provider_key: Optional[str] = None
    model_id: Optional[str] = None
    inference_config: dict[str, Any] = {}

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
    records = await get_messages_after(conn, conv_id)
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
        'inference_config': row[9],
        'messages': [
            {
                'id': record.id,
                'sequence_id': record.sequence_id,
                'element': record.element.model_dump(),
                'created_at': record.created_at,
            }
            for record in records
        ],
    }

async def delete_conversation(conv_id: int) -> bool:
    await cancel_generation(conv_id)
    async with mk_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute("DELETE FROM conversations WHERE id = %s RETURNING id", (conv_id,))
            if not await cur.fetchone():
                return False
    system.remove_sandbox(conv_id)
    return True

def _stream_response(conv_id: int, after_sequence_id: Optional[int]) -> StreamingResponse:
    async def stream():
        async for event in stream_conversation_events(conv_id, after_sequence_id):
            yield serialize_ndjson_event(event)

    return StreamingResponse(
        stream(),
        media_type='application/x-ndjson',
        headers={'X-Conversation-ID': str(conv_id)},
    )


@router.post('/api/conversations')
async def create_conversation_endpoint(payload: CreateConversationRequest):
    workspace = await get_workspace(payload.workspace_id)
    if workspace is None:
        return JSONResponse(status_code=400, content={'error': 'workspace not found'})
    if payload.agent_id is not None:
        agent = await get_agent_by_name(payload.agent_id)
        if agent is None:
            return JSONResponse(status_code=400, content={'error': 'agent not found'})
    async with mk_conn() as conn:
        conv_id = await create_conversation(
            conn, payload.workspace_id, payload.agent_id, inference_config={},
        )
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

    return _stream_response(conv_id, user_record.sequence_id)


@router.get('/api/conversations')
async def list_conversations(workspace_id: Optional[int] = None):
    async with mk_conn() as conn:
        conversations = await get_conversations(conn, workspace_id=workspace_id)
    return JSONResponse(content=conversations)

@router.get('/api/conversations/{conv_id}')
async def get_conversation(conv_id: int):
    async with mk_conn() as conn:
        details = await get_conversation_details(conn, conv_id)
    if details is None:
        return JSONResponse(status_code=404, content={'error': 'Not found'})
    return JSONResponse(content=details)

@router.get('/api/conversations/{conv_id}/stream')
async def stream_conversation_endpoint(conv_id: int, after_sequence_id: Optional[int] = None):
    # No existence check: an unknown conversation simply has nothing to replay.
    return _stream_response(conv_id, after_sequence_id)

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

    return _stream_response(conv_id, after_sequence_id)
