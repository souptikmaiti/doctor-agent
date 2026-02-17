import os
import logging
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import requests

from agentstack_sdk.server.context import RunContext
from agentstack_sdk.server.store.platform_context_store import PlatformContextStore
from agentstack_sdk.a2a.extensions.ui.agent_detail import EnvVar
from agentstack_sdk.a2a.types import AgentMessage
from agentstack_sdk.a2a.extensions import (
    AgentDetail, AgentDetailTool,
    CitationExtensionServer, CitationExtensionSpec, 
    TrajectoryExtensionServer, TrajectoryExtensionSpec, 
    LLMServiceExtensionServer, LLMServiceExtensionSpec
)
from agentstack_sdk.server import Server
from a2a.types import AgentSkill
from typing import Annotated
from a2a.types import Message, Part
from a2a.utils.message import get_message_text

logger = logging.getLogger(__name__)

load_dotenv()


class AgentState(TypedDict):
    query: str
    doctors_data: str
    response: str


class DoctorFinderAgent:
    """LangGraph agent to find doctors in India using Google Places API."""
    
    def __init__(self, google_api_key: str, google_places_api_key: str, model: str = "gemini-3-flash-preview"):
        """Initialize the doctor finder agent.
        
        Args:
            google_api_key: Google API key for Gemini
            google_places_api_key: Google Places API key
            model: Gemini model to use (e.g., 'gemini-3-flash-preview')
        """
        self.google_api_key = google_api_key
        self.google_places_api_key = google_places_api_key
        
        # Strip 'gemini:models/' prefix if present
        if model.startswith("gemini:models/"):
            model = model.replace("gemini:models/", "models/")
        elif model.startswith("gemini:"):
            model = model.replace("gemini:", "")
        
        self.model = model
        self.llm = ChatGoogleGenerativeAI(
            model=self.model,
            temperature=0.7,
            google_api_key=self.google_api_key
        )
        self.agent = self._create_graph()
    
    def fetch_doctors(self, state: AgentState) -> AgentState:
        """Fetch doctors using Google Places API."""
        query = state["query"]
        
        url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
        params = {
            "query": f"{query} doctor India",
            "key": self.google_places_api_key,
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
    
    def format_response(self, state: AgentState) -> AgentState:
        """Format the doctors data into user-friendly response using Gemini."""
        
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
        ai_response = self.llm.invoke(messages)
        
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
    
    def _create_graph(self):
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("fetch_doctors", self.fetch_doctors)
        workflow.add_node("format_response", self.format_response)
        
        # Add edges
        workflow.add_edge(START, "fetch_doctors")
        workflow.add_edge("fetch_doctors", "format_response")
        workflow.add_edge("format_response", END)
        
        return workflow.compile()
    
    def invoke(self, query: str) -> str:
        """Run the agent with a query.
        
        Args:
            query: User query for finding doctors
            
        Returns:
            Dictionary containing query, doctors_data, and response
        """
        res = self.agent.invoke({
            "query": query,
            "doctors_data": "",
            "response": ""
        })
        return res["response"]
    

server = Server()

@server.agent(
    name="DoctorFinderAgent",
    detail=AgentDetail(
        interaction_mode="multi-turn",
        input_placeholder="Enter your query to find doctors in India",
        tools=[
            AgentDetailTool(name="find_doctors", description="Find doctors in India")
        ],
        user_greeting="Hello! I'm your Doctor Finder Assistant. I can help you find doctors in India. Please enter your query.",
        variables=[
            EnvVar(
                name="GOOGLE_PLACES_API_KEY",
                description="Google Places API Key",
                required=True
            ),
            EnvVar(
                name="GOOGLE_API_KEY",
                description="Google API Key",
                required=True
            )
        ],
        framework="LangGraph"
    ),
    skills=[
        AgentSkill(
            id="doctor-finder-agent",
            name="Doctor Finder Agent",
            description="Finds doctors in India based on user queries.",
            tags=["Healthcare", "Doctor", "India"],
            examples=[
                "Find cardiologists in Mumbai, Maharashtra",
                "Find dermatologists in Delhi, India",
                "Find orthopedic surgeons in Bangalore, Karnataka"
            ]
        )
    ],
)
async def doctor_finder_agent_wrapper(
    input: Message,
    context: RunContext,
    trajectory: Annotated[TrajectoryExtensionServer, TrajectoryExtensionSpec()],
    llm: Annotated[
        LLMServiceExtensionServer, 
        LLMServiceExtensionSpec.single_demand(
            suggested=("gemini:gemini-3-flash-preview",)
        )
    ],
):
    
    """
    Agent to find doctors in India using Google Places API.
    """

    # await context.store(input)
    prompt = get_message_text(input)
    logger.info(f"Received prompt: {prompt}")
    print(f"Received prompt: {prompt}")

    if not prompt:
        yield AgentMessage(text="No input provided.")
        return
    
    yield trajectory.trajectory_metadata(title="User Query", content=f"Received: '{prompt}'")

    if llm and llm.data and llm.data.llm_fulfillments:
        llm_config = llm.data.llm_fulfillments.get("default")
    else:
        yield AgentMessage(text="LLM selection is required.")
        return

    if not llm_config:
        yield AgentMessage(text="No LLM configuration available from the extension.")
        return
    
    google_places_api_key = os.environ.get("GOOGLE_PLACES_API_KEY")
    if not google_places_api_key:
        yield AgentMessage(text="GOOGLE_PLACES_API_KEY is required.")
        return
    
    google_api_key = os.environ.get("GOOGLE_API_KEY")
    if not google_api_key:
        yield AgentMessage(text="GOOGLE_API_KEY is required.")
        return
    
    yield trajectory.trajectory_metadata(title="Agent Setup", content="Initializing HealthcareResearchAgent with Google search")
    
    agent = DoctorFinderAgent(
        google_api_key=google_api_key,
        google_places_api_key=google_places_api_key,
        model=llm_config.api_model or "gemini-3-flash-preview"
    )

    response = agent.invoke(prompt)

    yield AgentMessage(text=response)

def run():
    server.run(
        host="0.0.0.0", 
        port=8000
    )
