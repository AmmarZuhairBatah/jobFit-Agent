"""One-time check: your Groq key works and the model can call a tool.
Run:  python check_groq.py
Success prints:  OK - model called add_numbers(2, 3) and answered: ...
"""
import json
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not os.getenv("GROQ_API_KEY"):
    raise SystemExit("FAIL - GROQ_API_KEY missing. Copy .env.example to .env and paste your key.")

client = Groq()

tools = [{
    "type": "function",
    "function": {
        "name": "add_numbers",
        "description": "Add two numbers and return the sum.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
    },
}]

messages = [{"role": "user", "content": "Use the add_numbers tool to add 2 and 3."}]
resp = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
msg = resp.choices[0].message

if not msg.tool_calls:
    raise SystemExit(f"FAIL - model answered without calling the tool: {msg.content}")

call = msg.tool_calls[0]
args = json.loads(call.function.arguments)
result = args["a"] + args["b"]

messages.append({
    "role": "assistant",
    "content": msg.content or "",
    "tool_calls": [{
        "id": call.id,
        "type": "function",
        "function": {"name": call.function.name, "arguments": call.function.arguments},
    }],
})
messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps({"sum": result})})

final = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
print(f"OK - model called add_numbers({args['a']}, {args['b']}) and answered: {final.choices[0].message.content}")
