import asyncio
import json
from contextlib import contextmanager
from typing import Any, Iterator, cast

from pydantic import BaseModel

from backend import conversation
from backend.domain import ToolOutcome
from backend.inference.engine import FinishedMessage, FinishedToolCall, StreamingMessage
from backend.tools import RegisteredTool, TOOL_REGISTRY, ToolContext
from tests.helpers import BaseTestCase, Raise, Wait, Yield


async def _read_events(response: Any) -> list[dict[str, Any]]:
    return [json.loads(line) async for line in response.aiter_lines() if line]


class _EmptyInput(BaseModel):
    pass


def _invalid_outcome_tool() -> RegisteredTool:
    """A real registry entry whose executor returns an invalid outcome.

    The call starts for real and fails before it can be stored, which is the
    case the retry gate must treat as unsafe.
    """

    async def executor(_input: _EmptyInput, _context: ToolContext) -> ToolOutcome:
        return cast(ToolOutcome, None)

    return RegisteredTool(
        name='explode',
        schema={
            'name': 'explode',
            'description': 'test tool',
            'parameters': {'type': 'object', 'properties': {}},
        },
        input=_EmptyInput,
        executor=executor,
    )


@contextmanager
def _retry_delays(delays: tuple[float, ...]) -> Iterator[None]:
    """Use a shorter backoff for this test, restoring the real policy after."""
    original = conversation.RETRY_DELAYS_SECONDS
    conversation.RETRY_DELAYS_SECONDS = delays
    try:
        yield
    finally:
        conversation.RETRY_DELAYS_SECONDS = original


class TestGenerationRetry(BaseTestCase):

    async def _conversation(self) -> int:
        workspace = await self._helper_create_workspace()
        response = await self.client.post(
            '/api/conversations',
            json={'workspace_id': workspace.id},
        )
        self.assertEqual(response.status_code, 201, response.text)
        return int(response.json()['id'])

    async def _prompt(self, conversation_id: int, prompt: str = 'Hello') -> Any:
        return await self.client.post(
            f'/api/conversations/{conversation_id}/prompt',
            json={
                'prompt': prompt,
                'provider_key': 'mock_e2e',
                'model_id': 'model-1',
                'inference_config': {},
            },
        )

    async def _messages(self, conversation_id: int) -> list[dict[str, Any]]:
        response = await self.client.get(f'/api/conversations/{conversation_id}')
        self.assertEqual(response.status_code, 200, response.text)
        return list(response.json()['messages'])

    async def test_failure_before_output_retries_and_then_succeeds(self):
        # The failed attempt streamed something, but never finalized it.
        self.mock_provider.schedule_stream(
            Yield(streaming=StreamingMessage(content='partial')),
            Raise(RuntimeError('connection lost')),
        )
        self.mock_provider.schedule_stream(Yield(finished=FinishedMessage(content='recovered')))
        conversation_id = await self._conversation()

        with _retry_delays((0.0,)):
            response = await self._prompt(conversation_id)
            self.assertEqual(response.status_code, 200, response.text)
            events = await _read_events(response)

        self.assertEqual(self.mock_provider.calls, 2)
        types = [event['type'] for event in events]
        self.assertIn('generation_retry', types)
        self.assertNotIn('generation_error', types)
        retry = next(event for event in events if event['type'] == 'generation_retry')
        self.assertEqual((retry['attempt'], retry['max_attempts']), (2, 2))
        self.assertEqual(
            [event['content'] for event in events if event['type'] == 'message'],
            ['partial', 'recovered'],
        )

        # The partial attempt is not part of the transcript; only the winner is.
        messages = await self._messages(conversation_id)
        self.assertEqual(
            [(message['element']['type'], message['element'].get('content')) for message in messages],
            [('prompt', 'Hello'), ('message', 'recovered')],
        )

        # A replay shows the transcript, not the failed attempt or its notice.
        replay = await self.client.get(
            f'/api/conversations/{conversation_id}/stream?after_sequence_id=0',
        )
        replay_events = await _read_events(replay)
        self.assertEqual(
            [(event['type'], event.get('content')) for event in replay_events if 'content' in event],
            [('prompt', 'Hello'), ('message', 'recovered')],
        )
        self.assertNotIn('generation_retry', [event['type'] for event in replay_events])

    async def test_retry_state_resets_for_a_new_prompt(self):
        self.mock_provider.schedule_stream(Raise(RuntimeError('first failure')))
        self.mock_provider.schedule_stream(Yield(finished=FinishedMessage(content='first answer')))
        self.mock_provider.schedule_stream(Raise(RuntimeError('second failure')))
        self.mock_provider.schedule_stream(Yield(finished=FinishedMessage(content='second answer')))
        conversation_id = await self._conversation()

        with _retry_delays((0.0,)):
            first = await self._prompt(conversation_id, 'One')
            first_events = await _read_events(first)
            second = await self._prompt(conversation_id, 'Two')
            second_events = await _read_events(second)

        first_retry = next(event for event in first_events if event['type'] == 'generation_retry')
        second_retry = next(event for event in second_events if event['type'] == 'generation_retry')
        self.assertEqual(first_retry['attempt'], 2)
        self.assertEqual(second_retry['attempt'], 2)

    async def test_retries_stop_after_the_limit(self):
        for _ in range(5):
            self.mock_provider.schedule_stream(Raise(RuntimeError('provider is down')))
        conversation_id = await self._conversation()

        with _retry_delays((0.0, 0.0, 0.0, 0.0)):
            response = await self._prompt(conversation_id)
            events = await _read_events(response)

        self.assertEqual(self.mock_provider.calls, 5)
        retries = [event for event in events if event['type'] == 'generation_retry']
        self.assertEqual([event['attempt'] for event in retries], [2, 3, 4, 5])
        self.assertEqual(events[-1]['type'], 'generation_error')
        self.assertEqual(events[-1]['message'], 'provider is down')

    async def test_cancelling_during_the_retry_delay_does_not_retry(self):
        self.mock_provider.schedule_stream(Raise(RuntimeError('provider is down')))
        self.mock_provider.schedule_stream(Yield(finished=FinishedMessage(content='never')))
        conversation_id = await self._conversation()

        # A long pause gives the test time to cancel before the next attempt.
        with _retry_delays((10.0,)):
            pending = asyncio.create_task(self._prompt(conversation_id))
            for _ in range(200):
                state = conversation.active_generations.get(conversation_id)
                if state is not None and state.last_retry_event is not None:
                    break
                await asyncio.sleep(0.01)
            else:
                self.fail('generation did not enter its retry delay')

            cancelled = await self.client.post(f'/api/conversations/{conversation_id}/cancel')
            self.assertEqual(cancelled.status_code, 200, cancelled.text)
            response = await asyncio.wait_for(pending, 2)
            events = await _read_events(response)

        self.assertEqual(self.mock_provider.calls, 1)
        self.assertIn('generation_retry', [event['type'] for event in events])
        self.assertNotIn('generation_error', [event['type'] for event in events])

    async def test_no_retry_when_a_tool_fails_before_finalizing(self):
        tool = _invalid_outcome_tool()
        TOOL_REGISTRY.append(tool)
        self.addCleanup(TOOL_REGISTRY.remove, tool)
        self.mock_provider.schedule_stream(
            Yield(finished=FinishedToolCall(name='explode', parameters='{}')),
        )
        conversation_id = await self._conversation()

        with _retry_delays((0.0,)):
            response = await self._prompt(conversation_id)
            events = await _read_events(response)

        # The tool started, so the attempt is not repeated even though nothing
        # was finalized.
        self.assertEqual(self.mock_provider.calls, 1)
        self.assertNotIn('generation_retry', [event['type'] for event in events])
        self.assertEqual(events[-1]['type'], 'generation_error')

    async def test_no_retry_after_a_tool_was_stored(self):
        # The tool runs and is stored, then the next provider call fails; the
        # failed attempt is not repeated because the tool already had an effect.
        self.mock_provider.schedule_stream(
            Yield(finished=FinishedToolCall(
                name='bash',
                parameters=json.dumps({'command': 'true'}),
            )),
        )
        self.mock_provider.schedule_stream(Raise(RuntimeError('provider is down')))
        conversation_id = await self._conversation()

        with _retry_delays((0.0,)):
            response = await self._prompt(conversation_id)
            events = await _read_events(response)

        self.assertEqual(self.mock_provider.calls, 2)
        self.assertNotIn('generation_retry', [event['type'] for event in events])
        self.assertEqual(events[-1]['type'], 'generation_error')
        self.assertEqual(events[-1]['message'], 'provider is down')

        messages = await self._messages(conversation_id)
        tool_calls = [message for message in messages if message['element']['type'] == 'tool_call']
        self.assertEqual(len(tool_calls), 1)

    async def test_only_one_generation_runs_per_conversation(self):
        self.mock_provider.schedule_stream(Wait())
        conversation_id = await self._conversation()

        pending = asyncio.create_task(self._prompt(conversation_id))
        for _ in range(200):
            if self.mock_provider.calls >= 1:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(self.mock_provider.calls, 1)

        competing = await self._prompt(conversation_id)
        self.assertEqual(competing.status_code, 409, competing.text)

        self.assertEqual((await self.client.post(
            f'/api/conversations/{conversation_id}/cancel',
        )).status_code, 200)
        first = await asyncio.wait_for(pending, 2)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(self.mock_provider.calls, 1)
