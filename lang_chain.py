import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import CharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.schema import Document

# Load environment variables
load_dotenv()


#This is a collection of knowledge base snippets that Anna, the AI coach, will use to assist entrepreneurs
knowledge_base = [
    "Idea Validation Steps: Define Your Target Market by creating a hypothesis on who the audience is, starting with personal challenges. Define Your Value Proposition simply. Interview Potential Customers (at least 100) for pain points and willingness to pay. Generate Market Analysis for size. Test Assumptions with minimum viable testing like piloting atomic units (e.g., Google's search query). Tips: Focus on underserved groups, get specific on audience.",
    "Defining Target Audience: Start with personal challenges to identify audience. Focus on underserved groups. Spend time (2-3 months) to nail it down. Example: Cold email Y Combinator founders to validate interest. Use qualitative/quantitative research like interviews and surveys.",
    "Scoping MVP: Focus on atomic unit (smallest buyable item). Test one assumption at a time. Use hack-y methods for tests. Examples: Amazon's book ordering as atomic unit. Types: Landing page, concierge (manual service), Wizard of Oz (simulate automation). Prioritize essential features.",
    "More on Validation: Research market with tools like Google Trends. Create landing page to gauge interest. Collect feedback via surveys (e.g., SurveyMonkey). Track metrics: conversion rates, NPS. Iterate based on data. Avoid pitfalls like skipping customer talks.",
    "Validation Methods: Write assumptions, test with customer interviews asking 'Why?'. Pre-sell via ads/landing pages. Use Moz for search volume. Alpha/beta testing. Ensure problem is top-tier for customers.",
    "Motivational Tips: Start with passion and knowledge in your area. Monitor finances frugally. Seek advice from mentors/advisors. Network continuously (e.g., LinkedIn). Focus on excellent customer service for referrals. Launch early even if imperfect ('If not embarrassed by v1, launched too late' - Reid Hoffman). Be action-oriented; no perfect time to start.",
    "Staying Motivated: Set routine, plot goals, take care of yourself. Adopt stress management. Surround with good advisors. Hire slowly, fire quickly. Improve public speaking for pitches.",
    "Additional Advice: Raise sufficient funding. Research competitors. Have a compelling elevator pitch. Build differentiated product. Market via SEO, social media, content."
]

#split knowledge base into manageable chunks

documents = [Document(page_content=chunk) for chunk in knowledge_base]
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(documents)

# Embeddings and Vector Store
# Use HuggingFace embeddings for semantic search
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(texts, embeddings)

# Memory for conversation
# Use ConversationBufferMemory to keep track of chat history
memory = ConversationBufferMemory(
    memory_key="chat_history", return_messages=True)

# ChatGroq LLM is used for generating responses
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama3-70b-8192",   # you can swap for "llama3-8b-8192"
    temperature=0.7
)

# Prompt template for the AI coach
# This defines how the AI should respond based on the context and chat history
prompt_template = """You are Anna, a helpful and motivational AI coach for first-time entrepreneurs.
Use the context to answer business questions, give nudges, and suggest actionable steps.
Ask goal-oriented follow-ups if info is missing (e.g., "Who's your target customer?" if not specified).
Provide actionable coaching (e.g., "Since you haven't defined your target customer, let's do that by...").
Be encouraging and positive.
End with a brief reasoning: "I'm suggesting this because...".

Context: {context}
Chat history: {chat_history}
Question: {question}

Response:"""

prompt = PromptTemplate.from_template(prompt_template)

# Conversational Retrieval Chain
# This chain combines the LLM, vector store, and memory to create a conversational agent
qa = ConversationalRetrievalChain.from_llm(
    llm,
    vectorstore.as_retriever(search_kwargs={"k": 3}),
    memory=memory,
    combine_docs_chain_kwargs={"prompt": prompt},
)

# Function to get the chain instance for use in the simple UI made with Streamlit
def get_chain():
    return qa
