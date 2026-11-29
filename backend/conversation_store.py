"""Persistence for conversations and their message journal."""

import json
from typing import Any, Optional

from pydantic import BaseModel

from backend.database import AsyncConnection, mk_conn
from backend.domain import (
    ApprovalRequest,
    ConversationElement,
    ToolCall,
    stored_element_adapter,
)


class StoredMessageRecord(BaseModel):
    id: int
    conversation_id: int
    sequence_id: int
    element: ConversationElement
    created_at: str


async def create_conversation(
    conn: AsyncConnection,
    workspace_id: Optional[int],
    agent_id: Optional[str] = None,
    provider_key: Optional[str] = None,
    model_id: Optional[str] = None,
    *,
    inference_config: dict[str, Any],
) -> int:
    async with conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO conversations (workspace_id, agent_id, provider_key, model_id, inference_config)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id
            """,
            (workspace_id, agent_id, provider_key, model_id, json.dumps(inference_config)),
        )
        row = await cur.fetchone()
        assert row is not None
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
            'inference_config': row[4],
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
        assert row is not None
        return row[0]

async def _allocate_next_sequence_id(conn: AsyncConnection, conv_id: int) -> int:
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
            parsed = stored_element_adapter.validate_python(row[3])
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
        return row[0] if row else None


async def get_messages_for_continuation(conv_id: int) -> list[tuple[int, ConversationElement]]:
    ctx: list[tuple[int, ConversationElement]] = []
    async with mk_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT id, elements FROM messages WHERE conversation_id = %s ORDER BY sequence_id ASC", (conv_id,))
            async for row in cur:
                message_id, element = row
                ctx.append((message_id, stored_element_adapter.validate_python(element)))
    return ctx


async def insert_message_now(conv_id: int, element: ConversationElement) -> StoredMessageRecord:
    async with mk_conn() as conn:
        return await insert_message(conn, conv_id, element)


async def insert_blocking_tool_call(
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
