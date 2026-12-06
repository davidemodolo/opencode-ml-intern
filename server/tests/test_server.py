import asyncio

from mcp import Client

from ml_intern_mcp import __version__
from ml_intern_mcp.research import research_tools
from ml_intern_mcp.server import build_server, reconcile_forever


async def test_server_info():
    async with Client(build_server([])) as client:
        result = await client.call_tool("server_info", {})
    assert result.structured_content == {"name": "ml-intern-mcp", "version": __version__}


async def test_research_tools_are_listed_with_their_specs():
    tools = research_tools()
    async with Client(build_server(tools)) as client:
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    for tool in tools:
        assert listed[tool.name].input_schema == tool.parameters
    assert {"hf_papers", "hf_inspect_dataset", "github_read_file", "hf_repo_write"} <= listed.keys()


async def test_reconcile_loop_survives_an_error():
    class FlakyService:
        calls = 0

        def reconcile(self):
            self.calls += 1
            if self.calls == 1:
                raise OSError("disk full")

    service = FlakyService()
    task = asyncio.create_task(reconcile_forever(service, interval=0.01))
    for _ in range(100):
        if service.calls >= 3:
            break
        await asyncio.sleep(0.01)
    task.cancel()
    assert service.calls >= 3
