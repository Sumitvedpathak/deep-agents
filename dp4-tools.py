import os
import dotenv
import sys
from deepagents import create_deep_agent
from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain.agents.middleware import TodoListMiddleware

dotenv.load_dotenv()
MODE = sys.argv[1] if len(sys.argv) > 1 else "files"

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

model_name = os.getenv("LLM_MODEL")

FILLER = (
    "Analysts note that conditions vary by district and season, and that the figures "
    "below should be read alongside local context. Operators continue to adjust fleet "
    "sizes, charging schedules and parking rules in response to demand, city feedback "
    "and weather. Several stakeholder groups, including cyclists, pedestrians and "
    "business associations, have submitted comments, and the discussion remains "
    "ongoing. Methodology follows standard industry practice, with data collected "
    "from operator reports and city counters across the full calendar year."
)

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
    s = SOURCES.get(source_id)
    return _make_body(s) if s else f"No source with id {source_id}"

if MODE == "files":
    SYSTEM_PROMPT = f"""You write short reports using the available sources. 
    You write short reports. For each source: call fetch_source, then save THREE key
    facts in your own words (not a copy of the text) to /notes/<source_id>.md.
    When all sources are noted, write the report to /report.md using only your notes.
    Your final reply should say the report is done and summarize it in 2 sentences.
    State only facts from your notes. Do not add evaluations (strong, robust, low,
    strict, comprehensive), and do not add a conclusion that isn't in the notes."""
else:
    SYSTEM_PROMPT = "You write short reports using the available sources."

agent = create_deep_agent(
    model=model_name, 
    system_prompt=SYSTEM_PROMPT,
    tools=[list_sources, fetch_source], 
    # middleware=[TodoListMiddleware()]
)



input_data = {"messages":[{"role":"user","content":"Write a report based on the sources."}]}
result = agent.invoke(input_data)
# print("state keys:", list(response.keys()))
# print("\n\n\nResponse:", response)

print("=== FINAL ANSWER ===")
print(result["messages"][-1].content[:150])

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
        print([c["name"] for c in m.tool_calls])
        # turn += 1

print("""\n=== TOKEN USAGE (Pillar 4) ===""")
in_tok = out_tok = calls = 0
prev = len(input_data["messages"])
new_msgs = result["messages"][prev:]
for m in new_msgs:
    if m.type == "ai":
        calls += 1
        u = getattr(m, "usage_metadata", None) or {}
        in_tok += u.get("input_tokens", 0)
        out_tok += u.get("output_tokens", 0)
    for c in getattr(m, "tool_calls", []):
        if c["name"] == "write_todos":
            print("PLAN:", c["args"])
print(f"LLM calls: {calls}, input tokens: {in_tok}, output tokens: {out_tok}")


# print("\n=== FILE CONTENTS (Pillar 5) ===")
# for path, f in result["files"].items():
#     content = f["content"] if isinstance(f, dict) else f
#     if isinstance(content, list):          # older versions store lines
#         content = "\n".join(content)
#     print(f"\n--- {path} ---\n{content}")



print("\n=== 2nd Run ===")
def usage(msgs):
    calls = inp = out = 0
    for m in msgs:
        if m.type == "ai":
            calls += 1
            u = getattr(m, "usage_metadata", None) or {}
            inp += u.get("input_tokens", 0)
            out += u.get("output_tokens", 0)
    return calls, inp, out

result2 = agent.invoke({
    "messages": [{"role": "user",
                  "content": "Open /report.md and cut the 'Usage and Mobility Trends' section down to one sentence."}],
    "files": result["files"],
})
print([c["name"] for m in result2["messages"] if m.type == "ai" for c in m.tool_calls])
print("B:", usage(result2["messages"]))
print(result2["files"]["/report.md"])