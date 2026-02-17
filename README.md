# Doctor Finder Agent

A LangGraph-based AI agent that helps users find doctors in India using Google Places API and Gemini AI for intelligent, user-friendly responses.

## Features

- 🔍 **Smart Doctor Search**: Find doctors by city, state, and specialty across India
- 🤖 **AI-Powered Responses**: Uses Google Gemini to format results in a friendly, conversational manner
- 🏥 **Real-Time Data**: Fetches live doctor information from Google Places API
- ⭐ **Ratings & Details**: Includes doctor ratings, addresses, and contact information
- 🔄 **LangGraph Workflow**: Clean 2-node architecture for fetch and format operations

## Architecture

```
User Query → [Node 1: Fetch Doctors] → [Node 2: Format Response] → User-Friendly Output
              (Google Places API)        (Gemini AI)
```

## Prerequisites

- Python 3.11+
- [UV package manager](https://github.com/astral-sh/uv)
- Google API Key (for Gemini)
- Google Places API Key

## Installation

1. **Clone the repository**

```bash
cd doctors-agent
```

2. **Install UV** (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

3. **Install dependencies**

```bash
uv sync
```

4. **Set up environment variables**

Create a `.env` file in the project root:

```bash
GOOGLE_API_KEY=your_gemini_api_key_here
GOOGLE_PLACES_API_KEY=your_places_api_key_here
```

## Getting API Keys

### Google Gemini API Key

1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Click "Create API Key"
3. Copy the key to your `.env` file

### Google Places API Key

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing one
3. Enable **Places API (New)** or **Places API**
4. Go to **Credentials** → **Create Credentials** → **API Key**
5. Copy the key to your `.env` file

**Important**: Make sure to enable billing and the Places API in your Google Cloud project.

## Usage

### Basic Usage

```bash
uv run doctor_agent/agent.py
```

### Using the Agent Class

```python
from doctor_agent import DoctorFinderAgent

# Initialize agent
agent = DoctorFinderAgent(
    google_api_key="your_gemini_api_key",
    google_places_api_key="your_places_api_key",
    model="gemini-2.0-flash-exp"  # Optional, default model
)

# Find doctors
result = agent.invoke("Find cardiologists in Mumbai, Maharashtra")

print(result["response"])
```

### Multiple Queries

```python
from doctor_agent.agent import run_agent

queries = [
    "Find cardiologists in Mumbai, Maharashtra",
    "Search for dermatologists in Bangalore, Karnataka",
    "Find pediatricians in Delhi"
]

for query in queries:
    run_agent(query)
```

## Project Structure

```
doctors-agent/
├── doctor_agent/
│   ├── __init__.py              # Package exports
│   ├── agentstack_doctors.py   # Main DoctorFinderAgent class
│   └── agent.py                 # CLI runner and run_agent function
├── .env                         # Environment variables (not in git)
├── .env.example                 # Example environment file
├── pyproject.toml               # UV project configuration
├── Dockerfile                   # Docker configuration
├── main.py                      # Example usage script
└── README.md                    # This file
```

## Docker Deployment

Build and run with Docker:

```bash
# Build image
docker build -t doctor-finder-agent .

# Run container
docker run -p 8000:8000 \
  -e GOOGLE_API_KEY=your_key \
  -e GOOGLE_PLACES_API_KEY=your_key \
  doctor-finder-agent
```

## API Response Format

The agent returns a dictionary with:

```python
{
    "query": "Find cardiologists in Mumbai, Maharashtra",
    "doctors_data": "[{'name': 'Dr. Smith Clinic', 'address': '...', 'rating': 4.5}, ...]",
    "response": "Here are the top cardiologists in Mumbai:\n\n1. Dr. Smith Clinic..."
}
```

## Configuration

### Customize Model

```python
agent = DoctorFinderAgent(
    google_api_key="...",
    google_places_api_key="...",
    model="gemini-1.5-pro"  # Use different Gemini model
)
```

### Adjust Temperature

Modify in `agentstack_doctors.py`:

```python
self.llm = ChatGoogleGenerativeAI(
    model=self.model,
    temperature=0.7,  # Adjust for more/less creative responses
    google_api_key=self.google_api_key
)
```

## Troubleshooting

### `REQUEST_DENIED` Error

- Ensure Places API is enabled in Google Cloud Console
- Check that your API key has no IP restrictions (or add your IP)
- Verify billing is enabled on your Google Cloud project

### No Results Found

- Try broader search terms (e.g., "doctor" instead of specific specialty)
- Check if the city/state names are spelled correctly
- Verify the location exists in Google Places database

### Import Errors

```bash
# Reinstall dependencies
uv sync --reinstall
```

## Dependencies

- `langgraph>=0.2.0` - Graph-based agent framework
- `langchain-google-genai>=2.0.0` - Google Gemini integration
- `langchain-core>=0.3.0` - Core LangChain functionality
- `requests>=2.32.0` - HTTP requests for Places API
- `python-dotenv>=1.0.0` - Environment variable management

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Support

For issues or questions:
- Open an issue on GitHub
- Check Google Places API documentation
- Review Gemini API documentation

## Roadmap

- [ ] Add support for more search filters (open now, wheelchair accessible, etc.)
- [ ] Implement caching for repeated queries
- [ ] Add support for multiple languages
- [ ] Create web interface
- [ ] Add appointment booking integration
- [ ] Support for more countries beyond India

---

Built with ❤️ using LangGraph and Google Gemini