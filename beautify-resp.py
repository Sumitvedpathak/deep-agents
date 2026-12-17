import ast
import json
from pathlib import Path


class HumanMessage:
    def __init__(self, content="", **kwargs):
        self.content = content
        self.metadata = kwargs


class AIMessage:
    def __init__(self, content="", **kwargs):
        self.content = content
        self.metadata = kwargs


class ToolMessage:
    def __init__(self, content="", **kwargs):
        self.content = content
        self.metadata = kwargs


source = Path("test.json").read_text(encoding="utf-8")

quote = None
escaped = False
normalized = []
for character in source:
    if escaped:
        normalized.append(character)
        escaped = False
    elif character == "\\":
        normalized.append(character)
        escaped = True
    elif quote:
        if character == quote:
            quote = None
            normalized.append(character)
        elif character in "\r\n":
            normalized.append("\\n")
        else:
            normalized.append(character)
    elif character in "\"'":
        quote = character
        normalized.append(character)
    else:
        normalized.append(character)

source = "".join(normalized)

try:
    tree = ast.parse(source, mode="eval")
    data = eval(
        compile(ast.fix_missing_locations(tree), "<test.json>", "eval"),
        {"__builtins__": {}},
        {
            "HumanMessage": HumanMessage,
            "AIMessage": AIMessage,
            "ToolMessage": ToolMessage,
        },
    )
except (SyntaxError, NameError, ValueError) as error:
    raise ValueError("The file could not be parsed.") from error

with open("test-readable.txt", "w", encoding="utf-8") as output:
    for message in data["messages"]:
        if isinstance(message, HumanMessage):
            output.write("User:\n")
            output.write(str(message.content) + "\n\n")

        elif isinstance(message, AIMessage):
            output.write("Assistant:\n")

            if isinstance(message.content, str):
                output.write(message.content + "\n\n")
            else:
                for item in message.content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        output.write(item["text"] + "\n")

                    elif isinstance(item, dict) and item.get("type") == "tool_use":
                        output.write(
                            f"Tool call: {item['name']}\n"
                            f"Arguments: {json.dumps(item['input'], indent=2)}\n"
                        )

            output.write("\n")

        elif isinstance(message, ToolMessage):
            output.write("Tool result:\n")
            output.write(str(message.content) + "\n\n")
