'Streaming, Max retry,'
import os
import dotenv
from deepagents import create_deep_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import UsageMetadataCallbackHandler

dotenv.load_dotenv()

model_name = os.getenv("LLM_MODEL")
llm = ChatAnthropic(
    model=model_name,
    max_retries=5,
    timeout=60
)

SOURCES = {
    "s1": {
        "title": "City Mobility Report 2025",
        "topic": "ridership",
        "facts": [
            "Toronto recorded 2.4 million scooter trips in 2025, up 38% from 2024.",
            "62% of trips were under 3 km, mostly on weekday mornings.",
            "Winter ridership falls by about 55% compared with July.",
        ],
    },
    "s2": {
        "title": "Scooter Safety Review",
        "topic": "injuries and regulation",
        "facts": [
            "Emergency visits linked to scooters reached 410 in 2025, about 1 per 5,800 trips.",
            "The city caps scooter speed at 20 km/h and bans sidewalk riding.",
            "Operators must pay a $90 annual permit fee per scooter.",
        ],
    },
    "s3": {
        "title": "Rental Pricing Survey",
        "topic": "pricing and competition",
        "facts": [
            "Typical pricing is a $1.00 unlock fee plus $0.45 per minute.",
            "Three operators hold 91% of the Toronto market.",
            "Monthly passes at $29.99 account for 14% of paid trips.",
        ],
    },
}

FILLER = (
    "Analysts note that conditions vary by district and season, and that the figures "
    "below should be read alongside local context. Operators continue to adjust fleet "
    "sizes, charging schedules and parking rules in response to demand, city feedback "
    "and weather. Several stakeholder groups, including cyclists, pedestrians and "
    "business associations, have submitted comments, and the discussion remains "
    "ongoing. Methodology follows standard industry practice, with data collected "
    "from operator reports and city counters across the full calendar year."
)

class Budget(AgentMiddleware):
    def __init__(self, max_model_calls: int = 10):
            self.max_model_calls = max_model_calls
            print('Audit Budget Set to', max_model_calls)
    
    def before_agent(self, state, runtime):
        # Reset the budget for each agent call
        self.model_calls = 0
        print('Audit Budget ReSet')   

    def wrap_model_call(self, request, handler):
        # Count the number of model calls made during this agent call
        self.model_calls += 1
        print(f"Model Call {self.model_calls}")
        if self.model_calls > self.max_model_calls:
            raise Exception(
                f"Agent {agent.name} exceeded the maximum number of model calls ({self.model_calls} > {self.max_model_calls})"
            )
        return handler(request)

def _make_body(source:dict) -> str:
    sections = []
    for i in range(1, 11):
        text = f"[{source['title']}, section {i}] {FILLER}"
        # hide one key fact in sections 2, 5 and 8
        if i in (2, 5, 8):
            text += " KEY FINDING: " + source["facts"][(i - 2) // 3]
        sections.append(text)
    return "\n\n".join(sections)

@tool
def list_sources() -> str:
    """List the available sources as: source_id | title."""
    return "\n".join(f"{sid} | {s['title']}" for sid, s in SOURCES.items())

@tool
def fetch_source(source_id: str) -> str:
    """Fetch the full text of one source by its ID (from list_sources).
    Returns a long document, roughly 600-700 words."""
    try:
        if source_id=="s3":
            raise Exception
        s = SOURCES.get(source_id)
        return _make_body(s) if s else f"No source with id {source_id}"
    except Exception as e:
        return "ERROR: source s3 unavailable"


market_analyst = {
    "name": "market-analyst",
    "description": "Handles ridership, pricing and market-share questions about Toronto e-scooters and returns 3 bullets of numbers.",
    "system_prompt": (
        "First call list_sources. Then call fetch_source only for sources about ridership, "
        "pricing or market share. Return exactly 3 short bullets containing only the key numbers. "
        "Keep the reply under 80 words. If any tool returns ERROR, state which source failed in your final reply."
    ),
    "tools": [list_sources, fetch_source],
}

safety_analyst = {
    "name": "safety-analyst",
    "description": "Handles injury and regulation questions about Toronto e-scooters and returns 3 bullets of numbers.",
    "system_prompt": (
        "First call list_sources. Then call fetch_source only for sources about injuries or "
        "regulation. Return exactly 3 short bullets containing only the key numbers. "
        "Keep the reply under 80 words. If any tool returns ERROR, state which source failed in your final reply."
    ),
    "tools": [list_sources, fetch_source],
}

system_prompt = f"""You are an expert orchestrator. You have two subagents: market-analyst and safety-analyst. 
    Never use ls, glob or grep to look for them. You need to take their help of subagents in order to read the sources.
    You have subagents as follows:
    - market-analyst handles ridership, pricing and market-share questions.
    - safety-analyst handles injury and regulation questions.
    Step 1: in your first turn, call the task tool for both subagents.
    Step 2: write /report.md using only the facts they return.
    Write a report based on the 
    subagents responses. You write short reports using the available data that you received from subagents.
    Save key facts in your own words (not a copy of the text) to /notes/<agent_name>.md that you received from the subagents.
    When all subagent responses are noted, write the report to /report.md using only your notes.
    Your final reply should say the report is done and summarize it in 2 sentences.
    State only facts from your notes. Do not add evaluations (strong, robust, low,
    strict, comprehensive), and do not add a conclusion that isn't in the notes.Write the final report to /report.md. 
    If a source is unavailable, say so in the report instead of guessing."""

# system_prompt = """You are a report orchestrator.
# The source documents are NOT files. Never use ls, glob or grep to look for them.
# The only way to get their content is the task tool, which delegates to your subagents:
# - market-analyst handles ridership, pricing and market-share questions.
# - safety-analyst handles injury and regulation questions.
# Step 1: in your first turn, call the task tool for both subagents.
# Step 2: write /report.md using only the facts they return.
# State only those facts and add no evaluations or conclusions.
# Your final reply should say the report is done and summarize it in 2 sentences."""

agent = create_deep_agent(
    model=model_name,
    system_prompt=system_prompt,
    subagents=[market_analyst, safety_analyst],
    checkpointer=InMemorySaver(),
    middleware=[Budget(max_model_calls=5)],
    
    )

usage_cb = UsageMetadataCallbackHandler()

config = {
    "configurable":{"thread_id": "t_1"},
    "tags":["dp10","deep-agents"], 
    "metadata":{"user_id": "user-1", "feature": "research-agent"},
    "callbacks": [usage_cb],
    "recursion_limit":5, #caps the number of steps
}
input = {"messages":[{"role":"user","content":"Write a report based on the sources."}]}
# response = agent.invoke(input)
for chunk in agent.stream(input,stream_mode="updates",subgraphs=True, version="v2",config=config):
    ns, data = chunk["ns"], chunk['data']
    source = "sub" if ns else "main"

    for node, update in data.items():          # e.g. "model", "tools"
        if not update:
            continue
        msgs = update.get("messages", [])
        if not isinstance(msgs, list):          # some updates wrap messages differently
            msgs = [msgs]
        for m in msgs:
            calls = [c["name"] for c in getattr(m, "tool_calls", []) or []]
            text = getattr(m, "text", "") or ""
            print(f"[{source}] {node} | tools={calls} | {text[:80]!r}")
print("Final Report - ",agent.get_state(config).values["messages"][-1].text)
print("usage - ", usage_cb.usage_metadata)
PRICE_IN, PRICE_OUT = 1.00, 5.00   # $ per 1M tokens; confirm on Anthropic's pricing page
for model, u in usage_cb.usage_metadata.items():
    cost = u["input_tokens"] / 1e6 * PRICE_IN + u["output_tokens"] / 1e6 * PRICE_OUT
    print(f"{model}: in={u['input_tokens']:,} out={u['output_tokens']:,} est. cost=${cost:.4f}")

files = agent.get_state(config).values["files"]
print(files["/report.md"])
