"""Tool call decisions and privileged tool execution."""

from typing import Literal, Optional

from backend.conversation_store import get_conversation_config, insert_message
from backend.agents import get_agent_by_name
from backend.database import mk_conn
from backend.domain import (
    ToolCall,
    ToolCallDecision,
    ToolCallResult,
    ToolError,
    ToolOutcome,
    stored_element_adapter,
)
from backend.log_config import get_logger
from backend.scopes import resolve_workspace_scopes
from backend.tools import ToolContext, run_tool_call

logger = get_logger(__name__)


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

            elem = stored_element_adapter.validate_python(elem_dict)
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
