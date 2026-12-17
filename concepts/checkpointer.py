'Checkpointer holds everything, Todo, Lists, and Sate between threads., that is chat session, tool calls, replies, todos, and '
'toolcalls like write, read, update, etc.'
'In state if not specify where the LLMs working files go, it goes to state by default. It uses backend=StateBackend() internally, '
'by default so specifying it or not is one and the same.'


import os
import dotenv
from deepagents import create_deep_agent
from langgraph.checkpoint.memory import MemorySaver
from deepagents.backends import StateBackend


dotenv.load_dotenv()

model_name = os.getenv("LLM_MODEL")

SYSTEM_PROMPT = f"""You are an expert witty responser."""

agent = create_deep_agent(
    model=model_name,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=MemorySaver(), #If dont have this line, no info whill be saved accross the threads.
    backend=StateBackend(), #by default when checpointer is used, this is used internally, so specifying it or not is one and the same.
)

#checkpointer stores all the chat messages in that thread. No need to send all the messages adding and then sending it to agent.
config ={"configurable":{"thread_id":"thread1"}}

while True:
    user_input = input("Enter your message (or 'exit' to quit): ")
    if user_input.lower() == 'exit':
        break
    message={"messages":[{"role":"user","content":user_input}]}
    response = agent.invoke(message, config=config)
    print("Agent", response["messages"][-1].content)
