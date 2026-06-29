"""Model Context Protocol (MCP) integration.

Connects to one or more stdio MCP servers described in a JSON config file and
exposes each remote tool as a CrewAI :class:`BaseTool`. Connections are made
per-call (stateless) which keeps the integration robust inside long-lived
Streamlit sessions.

Config format (``MCP_CONFIG_PATH``)::

    {
      "servers": {
        "filesystem": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
          "env": {}
        }
      }
    }
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from crewai.tools import BaseTool
from pydantic import PrivateAttr

from ..config import get_settings

logger = logging.getLogger(__name__)


def _run_async(coro):
    """Run an async coroutine from sync code, even if a loop already exists."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # A loop is already running (rare in Streamlit threads): use a fresh loop.
    new_loop = asyncio.new_event_loop()
    try:
        return new_loop.run_until_complete(coro)
    finally:
        new_loop.close()


class MCPManager:
    """Discovers and invokes tools across configured MCP servers."""

    def __init__(self, config_path: str | None):
        self.config_path = config_path
        self.servers: dict[str, dict] = {}
        if config_path and Path(config_path).exists():
            try:
                data = json.loads(Path(config_path).read_text(encoding="utf-8"))
                self.servers = data.get("servers", {})
            except (json.JSONDecodeError, OSError) as exc:
                logger.error("Failed to read MCP config %s: %s", config_path, exc)

    @staticmethod
    def _params(server_cfg: dict):
        from mcp import StdioServerParameters

        return StdioServerParameters(
            command=server_cfg["command"],
            args=server_cfg.get("args", []),
            env=server_cfg.get("env") or None,
        )

    async def _alist_tools(self, server_cfg: dict) -> list[dict]:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        async with stdio_client(self._params(server_cfg)) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listing = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "schema": getattr(t, "inputSchema", {}) or {},
                    }
                    for t in listing.tools
                ]

    async def _acall_tool(self, server_cfg: dict, tool_name: str, arguments: dict) -> str:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        async with stdio_client(self._params(server_cfg)) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                parts: list[str] = []
                for block in result.content:
                    text = getattr(block, "text", None)
                    parts.append(text if text is not None else str(block))
                return "\n".join(parts)

    def list_tools(self, server_name: str) -> list[dict]:
        return _run_async(self._alist_tools(self.servers[server_name]))

    def call_tool(self, server_name: str, tool_name: str, arguments: dict) -> str:
        return _run_async(self._acall_tool(self.servers[server_name], tool_name, arguments))


class MCPTool(BaseTool):
    """Wraps a single remote MCP tool as a CrewAI tool.

    Arguments are passed as a JSON object string so a single generic wrapper can
    represent any MCP tool schema.
    """

    name: str = "mcp_tool"
    description: str = ""
    _manager: MCPManager = PrivateAttr()
    _server: str = PrivateAttr()
    _tool_name: str = PrivateAttr()

    def __init__(self, manager: MCPManager, server: str, tool: dict, **kwargs):
        schema_hint = json.dumps(tool.get("schema", {}))
        description = (
            f"[MCP:{server}] {tool.get('description', '')}\n"
            f"Provide arguments as a JSON object matching this schema: {schema_hint}"
        )
        super().__init__(
            name=f"{server}.{tool['name']}", description=description, **kwargs
        )
        self._manager = manager
        self._server = server
        self._tool_name = tool["name"]

    def _run(self, arguments: str = "{}") -> str:
        try:
            args: dict[str, Any] = json.loads(arguments) if arguments else {}
            if not isinstance(args, dict):
                args = {"input": args}
        except json.JSONDecodeError:
            args = {"input": arguments}
        try:
            return self._manager.call_tool(self._server, self._tool_name, args)
        except Exception as exc:  # noqa: BLE001 - report errors to the agent
            return f"MCP tool error ({self._server}.{self._tool_name}): {exc}"


def load_mcp_tools() -> list[BaseTool]:
    """Load all tools from configured MCP servers. Returns [] if none/failure."""
    settings = get_settings()
    if not settings.mcp_config_path:
        return []
    try:
        import mcp  # noqa: F401 - ensure the SDK is importable
    except ImportError:
        logger.warning("mcp package not installed; MCP tools disabled.")
        return []

    manager = MCPManager(settings.mcp_config_path)
    tools: list[BaseTool] = []
    for server_name, cfg in manager.servers.items():
        try:
            for tool_def in manager.list_tools(server_name):
                tools.append(MCPTool(manager, server_name, tool_def))
            logger.info("Loaded MCP tools from server '%s'", server_name)
        except Exception as exc:  # noqa: BLE001 - skip unreachable servers
            logger.error("Failed to load MCP server '%s': %s", server_name, exc)
    return tools
