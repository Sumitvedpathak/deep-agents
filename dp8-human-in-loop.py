import os
from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain_core.tools import tool
from langgraph.types import Command
from langchain_anthropic import ChatAnthropic
from langchain.agents.middleware import TodoListMiddleware
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

model_name = os.getenv("LLM_MODEL").split(":", 1)[-1]
llm_model = ChatAnthropic(
    model=model_name,
    max_tokens=4000,
    # thinking={"type": "disabled"}
    thinking={"type": "adaptive", "display": "summarized"},
    )

VENUES = {
    "v1": {"name": "Maple Lodge",             "city": "Toronto",  "capacity": 20, "price_per_night": 1200},
    "v2": {"name": "Harbourview Hotel",       "city": "Toronto",  "capacity": 30, "price_per_night": 3200},
    "v3": {"name": "Cedar Conference Centre", "city": "Toronto", "capacity": 25, "price_per_night": 2000},
    "v4": {"name": "Skyline Suites",          "city": "Toronto",  "capacity": 8,  "price_per_night": 900},
    "v5": {"name": "Old Port Loft",           "city": "Montreal", "capacity": 20, "price_per_night": 1500},
}

# Venues that are already taken. Only book_venue should know about this.
BOOKED = {"v1"}

@tool
def search_venue(city: str, capacity: int)->str :
    """
    Search for a venue in the specified city that can accommodate the given capacity.
    Args:
        city (str): The city to search for venues.
        capacity (int): The minimum capacity required for the venue.
    Returns:
        One line per matching venue, cheapest first, as:
        venue_id | name | $price/night | capacity N
        Includes venues that may already be booked; booking availability is only
        known when you call book_venue. Returns "No venues found..." if empty.

    """
    print(f"Tool called: search_venue(city={city}, capacity={capacity})")
    matches = [
        f"{vid} | {v['name']} | {v['price_per_night']}/night | capacity {v['capacity']}"
        for vid, v in sorted(VENUES.items(), key=lambda kv: kv[1]["price_per_night"])
        if v["city"].lower() == city.lower() and v["capacity"] >= capacity
    ]
    return "\n".join(matches) or "No venues found matching the criteria."
    
@tool
def check_budget(venue_id:str, nights:int, budget:int)->str:
    """
    Check if the total cost for the specified venue and number of nights is within the given budget.
    Args:
        venue_id (str): The ID of the venue to check.
        nights (int): The number of nights to stay at the venue.
        budget (float): The budget to compare against.
    Returns:
        str: A message indicating whether the total cost is within the budget or not.
    """
    print(f"Tool called: check_budget(venue_id={venue_id}, nights={nights}, budget={budget})")
    if venue_id not in VENUES:
        return {"error": "Venue not found."}
    
    venue = VENUES[venue_id]
    total = venue["price_per_night"] * nights
    
    if total > budget:
        return f"{venue_id}: total ${total:,} vs budget ${budget:,}: OVER by ${total - budget:,}"
    return f"{venue_id}: total ${total:,} vs budget ${budget:,}: UNDER by ${budget - total:,}"

@tool
def book_venue(venue_id:str)->str:
    """
    Book the specified venue if it is available.
    Args:
        venue_id (str): The ID of the venue to book.
    Returns:
        dict: A dictionary indicating the success or failure of the booking.
    """
    print(f"Tool called: book_venue(venue_id={venue_id})")
    if venue_id not in VENUES:
        return {"error": "Venue not found."}
    
    if venue_id in BOOKED:
        return {"error": "Venue already booked."}
    
    BOOKED.add(venue_id)
    return {"success": f"Venue {venue_id} booked successfully."}


SYSTEM_PROMPT = (f"""You are a helpful travel agent and assistant that provides information about venues. 
Before calling any venue tool, ALWAYS call write_todos with your plan. After any failure (over budget, fully booked), 
call write_todos again with the revised plan. You can search for cheapest venues, you have access to the following tools: 
search_venue, check_budget, and book_venue. 
If a booking fails (venue already booked), do NOT stop and do NOT ask the user.
Immediately check the next cheapest venue and call book_venue for it.
Only give a final answer after a booking succeeds or no venue fits.""")

agent = create_deep_agent(
    model=llm_model,
    tools=[search_venue, check_budget, book_venue],
    system_prompt=SYSTEM_PROMPT,
    middleware=[TodoListMiddleware()], #opt-in for planning
    checkpointer=InMemorySaver(),
    interrupt_on={"book_venue": {"allowed_decisions":["approve", "reject"]}},
)

def show_thinking(msg):
    blocks = msg.content if isinstance(msg.content, list) else []
    for b in blocks:
        if b.get("type") == "thinking" and b.get("thinking"):
            print("\n[Thinking]", b["thinking"])


question = "I need a venue in Toronto for 15 people, for 2 nights, with a budget of $5000. Can you help me find one and book it?"
input_data = {"messages": []}
config = {"configurable": {"thread_id": "human-in-loop"}}
while(True):
    question = input("User: ")
    if question.lower() == 'exit':
        break
    input_data["messages"].append({"role": "user", "content": question})
    prev = len(input_data["messages"])
    response = agent.invoke(input_data, config=config)
    while "__interrupt__" in response:
        show_thinking(response["messages"][-1])
        if response["messages"][-1].text != "":
            print(f"Agent - {response["messages"][-1].text}")
        agent_res = response["__interrupt__"][0].value
        for req in agent_res["action_requests"]:
            venue = VENUES.get(req["args"]["venue_id"],{})
            print(f"\nApproval needed: Book Venue : {venue.get('name')}, city:{venue.get('city')}, Per night Charges:{venue.get('price_per_night')}")
            user = input("\nApprove booking? (yes/no): ")
            decision={}
            if user.lower() == "yes":
                decision = {"type":"approve"}
            else:
                decision = {"type":"reject","message":"User rejected the booking. Suggest looking for more cheaper alternatives."}
        response = agent.invoke(Command(resume={"decisions": [decision]}), config=config)
    print("Agent:", response["messages"][-1].text)