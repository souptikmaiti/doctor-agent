import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
import requests

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_PLACES_API_KEY = os.getenv("GOOGLE_PLACES_API_KEY")

# Define state
class AgentState(TypedDict):
    query: str
    doctors_data: str
    response: str

# Node 1: Fetch doctors from Google Places API
def fetch_doctors(state: AgentState) -> AgentState:
    """Fetch doctors using Google Places API."""
    query = state["query"]
    
    url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
    params = {
        "query": f"{query} doctor India",
        "key": GOOGLE_PLACES_API_KEY,
        "type": "doctor"
    }
    
    response = requests.get(url, params=params)
    data = response.json()
    
    if data["status"] != "OK":
        return {
            **state,
            "doctors_data": f"Error: {data.get('status')}. Please check if Places API is enabled."
        }
    
    results = []
    for place in data["results"][:5]:
        results.append({
            "name": place["name"],
            "address": place["formatted_address"],
            "rating": place.get("rating", "N/A"),
        })
    
    return {
        **state,
        "doctors_data": str(results) if results else "No doctors found."
    }

# Node 2: Format response using Gemini
def format_response(state: AgentState) -> AgentState:
    """Format the doctors data into user-friendly response using Gemini."""

    llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.7)
        
    prompt = f"""
    You are a helpful medical assistant. Based on the following doctor search results, 
    provide a clear, friendly, and well-formatted response to the user.

    User Query: {state['query']}

    Search Results:
    {state['doctors_data']}

    Format the response with:
    - A brief introduction
    - List of doctors with their details (name, address, rating)
    - Helpful suggestions or next steps

    Keep it concise and user-friendly.
    """
    
    messages = [HumanMessage(content=prompt)]
    ai_response = llm.invoke(messages)
    
    # Extract text from response
    response_text = ""
    if hasattr(ai_response, 'content'):
        content = ai_response.content
        # If content is a list of dicts with 'text' field
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and 'text' in item:
                    response_text += item['text']
        # If content is already a string
        elif isinstance(content, str):
            response_text = content
    
    return {
        **state,
        "response": response_text
    }

# Build the graph
def create_doctor_finder_graph():
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("fetch_doctors", fetch_doctors)
    workflow.add_node("format_response", format_response)
    
    # Add edges
    workflow.add_edge(START, "fetch_doctors")
    workflow.add_edge("fetch_doctors", "format_response")
    workflow.add_edge("format_response", END)
    
    return workflow.compile()

# Create agent
agent = create_doctor_finder_graph()

def run_agent(query: str):
    """Run the doctor finder agent with a query."""
    result = agent.invoke({
        "query": query,
        "doctors_data": "",
        "response": ""
    })
    
    print(f"\nQuery: {result['query']}")
    print(f"\n{'='*60}")
    print(f"Response:\n{result['response']}")
    print(f"{'='*60}\n")
    
    return result

if __name__ == "__main__":
    run_agent("Find cardiologists in Mumbai, Maharashtra")
