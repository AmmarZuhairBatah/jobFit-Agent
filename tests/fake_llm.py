"""A fake Groq client that replays scripted replies, so tests need no API key."""
import json
from types import SimpleNamespace as NS


def tool_reply(name, args=None, call_id="c1"):
    call = NS(id=call_id, function=NS(name=name, arguments=json.dumps(args or {})))
    return NS(choices=[NS(message=NS(content="", tool_calls=[call]))], usage=NS(prompt_tokens=10, completion_tokens=5))


def text_reply(text):
    return NS(choices=[NS(message=NS(content=text, tool_calls=None))], usage=NS(prompt_tokens=10, completion_tokens=5))


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if not self.replies:
            raise AssertionError("FakeClient ran out of scripted replies")
        return self.replies.pop(0)
