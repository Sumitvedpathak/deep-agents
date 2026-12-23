import os
import sys
import dotenv
from uuid import uuid4
from deepagents import create_deep_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from deepagents.backends import CompositeBackend,StateBackend,StoreBackend
from deepagents.backends.utils import create_file_data


dotenv.load_dotenv()

model_name = os.getenv("LLM_MODEL")

SYSTEM_PROMPT = """You are an expert responder. Save files at the exact paths requested by the user.
Keep answers concise and report whether file reads succeed or fail."""


#Create Memory
store = InMemoryStore()
store.put(("my-agent",), "/preferences.md",
          create_file_data("## Preferences\n\n- Keep answers in 1 sentenses\n"))

agent = create_deep_agent(
    model=model_name,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=MemorySaver(),
    store=store,
    memory="/memories/preferences.md",
    backend=CompositeBackend(
        default=StateBackend(),
        routes={"/memories/": StoreBackend(namespace=lambda rt:("my-agent",))},
    )
)


def answer(response):
    content = response["messages"][-1].content
    if isinstance(content, str):
        text = content
    else:
        text = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return text.encode("ascii", "replace").decode("ascii")


def run_blog_demo():
    thread1 = {"configurable": {"thread_id": "thread1"}}
    thread2 = {"configurable": {"thread_id": "thread2"}}

    first = agent.invoke(
        {"messages": [{"role": "user", "content": "Write 'Updated file /draft.md' to /draft.md, then confirm the saved path."}]},
        config=thread1,
    )
    print("=== thread1: write ===")
    print(answer(first))

    same_thread = agent.invoke(
        {"messages": [{"role": "user", "content": "Read /draft.md and print its exact contents."}]},
        config=thread1,
    )
    print("\n=== thread1: read ===")
    print(answer(same_thread))

    different_thread = agent.invoke(
        {"messages": [{"role": "user", "content": "Read /draft.md and print the result. Do not guess if it is missing."}]},
        config=thread2,
    )
    print("\n=== thread2: read ===")
    print(answer(different_thread))

    store_read = agent.invoke(
        {"messages": [{"role": "user", "content": "Read /memories/preferences.md and print its exact contents."}]},
        config=thread2,
    )
    print("\n=== thread2: store read ===")
    print(answer(store_read))


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_blog_demo()
    else:
        thread = "thread1"
        while True:
            user_input = input("Enter your message (or 'exit' to quit): ")
            if user_input.lower() == "exit":
                break
            if user_input.startswith("/t "):
                thread = user_input.split(" ", 1)[1]
                print("Switched to thread", thread)
                continue
            config = {"configurable": {"thread_id": thread}}
            message = {"messages": [{"role": "user", "content": user_input}]}
            response = agent.invoke(message, config=config)
            print("Agent", answer(response))
