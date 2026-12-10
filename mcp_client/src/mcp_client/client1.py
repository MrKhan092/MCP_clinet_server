import asyncio 
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
load_dotenv()

SERVERS = {
    "math": {
        "transport": "stdio",
        "command": "/Library/Frameworks/Python.framework/Versions/3.12/bin/uv",
        "args": [
            "run",
            "fastmcp",
            "run",
            "/Users/home/Desktop/Math_mcp_server/src/math_mcp_server/server.py",
        ],
    },
    "expense": {
        "transport": "streamable_http",
        "url": "https://track-exp.fastmcp.app/mcp",
    },
}
async def main():
    client = MultiServerMCPClient(SERVERS)
    tools=await client.get_tools()  

    named_tool={}
    for tool in tools:
        named_tool[tool.name]=tool


    llm=ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0
    )
    llm_with_tool=llm.bind_tools(tools)
    prompt="what is product of 12 and 15 using math tool ?"
    response=await llm_with_tool.ainvoke(prompt)

    if not getattr(response, "tool_calls", None):
        print(response.content)
        return

    selected_tool=response.tool_calls[0]["name"]
    selected_tool_args=response.tool_calls[0]["args"]
    selected_tool_id=response.tool_calls[0]["id"]
    tool_result=await named_tool[selected_tool].ainvoke(selected_tool_args)
  
    tool_message=ToolMessage(
        content=tool_result,
        tool_call_id=selected_tool_id,

    )
    final_response=await llm_with_tool.ainvoke([prompt,response,tool_message])
    print(final_response.content)

if __name__ == "__main__":
    asyncio.run(main())