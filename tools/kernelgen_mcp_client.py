# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Minimal KernelGen MCP client for scripts (Streamable HTTP; the /sse path only accepts POST/DELETE). Token only via env KG_AUTH="Bearer ..."; never write it to disk."""
import asyncio, os, json, httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client, create_mcp_http_client
URL = "https://kernelgen.flagos.io/sse"

async def with_session(fn):
    hc = create_mcp_http_client(headers={"Authorization": os.environ["KG_AUTH"]}, timeout=httpx.Timeout(60, read=900))
    async with hc:
        async with streamable_http_client(URL, http_client=hc) as (r, w, *_):
            async with ClientSession(r, w) as s:
                await s.initialize()
                return await fn(s)

async def list_tools(s):
    for t in (await s.list_tools()).tools:
        print("\n==", t.name, "\n", (t.description or "")[:800])
        print(json.dumps(t.input_schema, ensure_ascii=False)[:2000])

if __name__ == "__main__":
    asyncio.run(with_session(list_tools))
