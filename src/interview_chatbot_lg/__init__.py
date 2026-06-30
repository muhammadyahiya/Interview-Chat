"""Interview Chatbot (LangChain + LangGraph edition).

An agentic interview-preparation assistant orchestrated with LangGraph and built
on LangChain Expression Language (LCEL) chains over a local Ollama ``llama3.2``
model. Features parallel question generation, a LangGraph deep-research subgraph,
phased mock interviews, user-defined skills, and optional MCP tools.
"""
import logging
import os

# Disable any framework telemetry phone-home before heavy imports.
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "2.0.0"
