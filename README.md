# Anna: AI Coach for Entrepreneurs

Anna is an interactive AI-powered coaching assistant designed to guide first-time entrepreneurs through idea validation, target audience definition, MVP scoping, and startup motivation.  
The system combines **LangChain**, **Groq LLM**, **Hugging Face embeddings**, and **Streamlit** to deliver conversational, context-aware advice based on a custom knowledge base.

---

## Features

- Conversational AI coach with memory of previous interactions
- Knowledge retrieval from a curated set of entrepreneurship guidance documents
- Custom prompt template to ensure motivational and action-oriented responses
- User-friendly chat interface built with Streamlit
- Persistence of chat history during user sessions

---

## Project Structure
- lang_chain.py 
- app.py 
- requirements.txt 
- .env 
- README.md 


---

## Installation

### Prerequisites

- Python 3.9 or higher
- A Groq API key

### Setup

1. Clone the repository:

```bash
git clone https://github.com/naolselemon/ana-ai-agent.git
cd ana-ai-agent
```

2. Create and activate a virtual environment:

- python -m venv venv
- source venv/bin/activate   # On Windows: venv\Scripts\activate

3. Install dependencies:

- pip install -r requirements.txt


4. Create a .env file in the project root and add your API key:

- GROQ_API_KEY=your_api_key_here