"""Smoke-test a real stdio client/server exchange from a source checkout."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run():

    with tempfile.TemporaryDirectory() as tmp:
        server = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "gpu_lease",
                *["--db", str(Path(tmp) / "check.sqlite"), "serve"],
            ],
            env={"PYTHONUTF8": "1"},
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as client:
            init = await client.initialize()
            names = [t.name for t in (await client.list_tools()).tools]
            if names != ["plan_gpus"]:
                raise ValueError(names)
            response = await client.call_tool(names[0], {"mib": 1024})
            if response.isError:
                raise RuntimeError(response.content)
            data = response.structuredContent or json.loads(response.content[0].text)
            if data["decision"] not in ("admit", "wait"):
                raise ValueError("invalid decision")
            print(
                json.dumps(
                    dict(protocol=init.protocolVersion, tools=names, result=data),
                    ensure_ascii=False,
                    indent=2,
                )
            )


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(run(), timeout=60))
