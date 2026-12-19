import os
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

SYSTEM_PROMPT = f"""You are an expert responser. Save the required story that user provides in /memories/preferences.md. Keep it short and concise."""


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


#checkpointer stores all the chat messages in that thread. No need to send all the messages adding and then sending it to agent.
while True:
    user_input = input("Enter your message (or 'exit' to quit): ")
    if user_input.lower() == 'exit':
        break
    if user_input.startswith("/t "):
        thread = user_input.split(" ", 1)[1]
        print("Switched to thread", thread)
        continue
    config = {"configurable": {"thread_id": thread}}
    message={"messages":[{"role":"user","content":user_input}]}
    response = agent.invoke(message, config=config)
    print("Agent", response["messages"][-1].content)
    for item in store.search(("my-agent",)):      # same namespace as in your StoreBackend
        content = item.value["content"]
        if isinstance(content, list):             # some versions store lines as a list
            content = "\n".join(content)
        print(item.key)
        print(content)
        print("---")
