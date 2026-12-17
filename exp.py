"""
Worked build: all four pillars in one small deep agent.
Tested for imports/parameters on deepagents 0.7.x (needs `pip install deepagents langchain-anthropic python-dotenv`).
The model call itself needs your ANTHROPIC_API_KEY and LLM_MODEL in .env.

Task: compare three note-taking apps on price and offline support.
Facts live in an in-file dict, so results are repeatable and need no web search.
"""
import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain.agents.middleware import TodoListMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from deepagents import create_deep_agent

load_dotenv()
model_name = os.environ["LLM_MODEL"].split(":", 1)[-1]
llm = ChatAnthropic(model=model_name)

# ---------------------------------------------------------------- data + tool
# Deliberately wordy, so you can see why saving to a file beats keeping it in chat.
FACTS = {
    "notion": (
        "Notion overview. Pricing: Free plan for individuals; Plus plan about $10 per user per month "
        "billed monthly; Business plan higher. Offline: limited offline support, pages you opened "
        "recently may be available, but full offline editing is not guaranteed. Collaboration: "
        "real-time editing, comments, shared workspaces. Extra notes: databases, wikis, templates. "
    ) * 6,
    "obsidian": (
        "Obsidian overview. Pricing: Free for personal use; optional paid Sync add-on about $4 to $5 "
        "per month; optional Publish add-on. Offline: fully offline, notes are plain Markdown files "
        "stored on your device. Collaboration: limited, mostly via Sync or Git. Extra notes: plugins, "
        "graph view, local-first. "
    ) * 6,
    "evernote": (
        "Evernote overview. Pricing: Free plan with limits; Personal plan about $15 per month; "
        "Professional plan higher. Offline: offline access on paid plans. Collaboration: shared notes "
        "and notebooks. Extra notes: web clipper, document scanning. "
    ) * 6,
}


@tool
def get_company_facts(company: str) -> str:
    """Return a long fact sheet for one note-taking app.
    Args:
        company: one of 'notion', 'obsidian', 'evernote' (lowercase).
    """
    return FACTS.get(company.lower().strip(), "No data for that company.")


# ------------------------------------------------------------------ subagent
researcher = {
    "name": "researcher",
    "description": (
        "Use for researching ONE note-taking app in depth. Give it the app name, the file path to "
        "save details to, and the facts to find. Returns a short summary only."
    ),
    "system_prompt": (
        "You research one note-taking app.\n"
        "1. Call get_company_facts for the app named in the task.\n"
        "2. Save the useful details to the file path given in the task (use write_file).\n"
        "3. Reply with a summary of at most 5 lines: price, offline support, one strength. "
        "Do not paste the raw fact sheet in your reply."
    ),
    "tools": [get_company_facts],  # subagent's own tool; file tools are still available (tested)
}

# ------------------------------------------------------------ main agent prompt
#This prompt didnt called the write todos tool
# SYSTEM_PROMPT = """
# You are a research assistant that compares software for small teams.

# Process:
# - Plan first with write_todos for any task with 3 or more steps, and keep statuses current.
# - Research each app in its own `researcher` subagent. Issue all research tasks in the SAME turn so
#   they run in parallel. In each task description, state: the app name, the facts to find (price and
#   offline support), and the save path /research/<app>.md.
# - Never paste long source text into the chat. Raw detail belongs in files.
# - If you need one specific figure later, grep /research/ for it, then read only that slice.

# Output: write the final comparison to /report.md (a short table, then 3 bullet recommendations),
# then reply with the table.
# Done when every app has a /research file and /report.md exists.
# """

SYSTEM_PROMPT = """
You are a research assistant that compares software for small teams.

Process (follow in this order):
1. Plan your tasks and use write_todos to mark them.
   Do not call any other tool before it.
2. Research each app in its own `researcher` subagent. Issue all the task calls in the SAME turn.
   Each task description must state: the app name, the facts to find (price and offline support),
   and the save path /research/<app>.md.
3. After each step, call write_todos again to mark it completed.
4. To check a detail in a research file, use grep on /research/ first. Use read_file only with
   offset and limit on the lines grep found. Do not read whole files.
5. Write /report.md, mark the last todo completed, then reply with the table.

Output: write the final comparison to /report.md (a short table, then 3 bullet recommendations),
then reply with the table.
Done when every app has a /research file and /report.md exists.
"""

# --------------------------------------------------------------------- agent
agent = create_deep_agent(
    model=llm,
    system_prompt=SYSTEM_PROMPT,
    subagents=[researcher],
    middleware=[TodoListMiddleware()],  # planning is opt-in in v0.7
    checkpointer=InMemorySaver(),       # keeps files/todos across turns of the same thread_id
)

if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "compare-1"}}
    result = agent.invoke(
        {"messages": [{"role": "user",
                       "content": "Compare Notion, Obsidian and Evernote on price and offline support."}]},
        cfg,
    )

    print("=== FINAL ANSWER ===")
    print(result["messages"][-1].content)

    print("\n=== TODOS (Pillar 1) ===")
    for t in result.get("todos", []):
        print(f"[{t['status']}] {t['content']}")

    print("\n=== FILES (Pillar 2) ===")
    for path in result.get("files", {}):
        print(path)

    print("\n=== MAIN-AGENT TOOL CALLS (Pillars 1-3) ===")
    turn = 0
    for m in result["messages"]:
        if m.type == "ai" and m.tool_calls:
            print(turn, [c["name"] for c in m.tool_calls])
            turn += 1

    followup = agent.invoke(
    {"messages": [{"role": "user", "content": "What was Obsidian's sync add-on price? Check your saved notes."}]},
    cfg,   # same thread_id as before
    )
    print(followup["messages"][-1].content)
    for m in followup["messages"]:
        if m.type == "ai" and m.tool_calls:
            print([c["name"] for c in m.tool_calls])