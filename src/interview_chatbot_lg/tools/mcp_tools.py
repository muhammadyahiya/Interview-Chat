"""Load tools from configured MCP servers as LangChain tools.

Uses ``langchain-mcp-adapters`` to bridge stdio MCP servers into LangChain
``BaseTool`` objects. Config format (``MCP_CONFIG_PATH``)::

    {
      "servers": {
        "filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]}
      }
    }
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from ..config import get_settings

logger = logging.getLogger(__name__)


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def load_mcp_tools() -> list:
    """Return LangChain tools from configured MCP servers ([] if none/failure)."""
    settings = get_settings()
    if not settings.mcp_config_path or not Path(settings.mcp_config_path).exists():
        return []

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError:  # pragma: no cover
        logger.warning("langchain-mcp-adapters not installed; MCP disabled.")
        return []

    try:
        raw = json.loads(Path(settings.mcp_config_path).read_text(encoding="utf-8"))
        servers = raw.get("servers", {})
        # Normalise to the adapter's expected connection schema.
        connections = {
            name: {
                "command": cfg["command"],
                "args": cfg.get("args", []),
                "env": cfg.get("env") or None,
                "transport": "stdio",
            }
            for name, cfg in servers.items()
        }
        if not connections:
            return []
        client = MultiServerMCPClient(connections)
        tools = _run_async(client.get_tools())
        logger.info("Loaded %d MCP tool(s) from %d server(s).", len(tools), len(connections))
        return tools
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load MCP tools: %s", exc)
        return []
