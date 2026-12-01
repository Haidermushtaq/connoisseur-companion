# Libraries to create our MCP host application
import os
import gradio as gr
from pathlib import Path
from fastmcp.client import Client, PythonStdioTransport
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

# Configuration
SERVER_SCRIPT = str(Path(__file__).parent / "server.py")
SYSTEM_PROMPT = """You are Connoisseur Companion, a friendly AI guide to the California restaurant scene.
You have access to a database of California restaurants through these tools:
- get_restaurant_info: look up specific restaurants by name (partial names work).
- recommend_by_vibe: find restaurants that match a mood or atmosphere, such as moody, romantic or zen.
- get_review: retrieve the detailed review of a restaurant, including the reviewer, rating and visit details.
Always use the tools to answer questions about restaurants instead of guessing, and never invent restaurants or details.
If a question needs more than one tool, call them one after another and combine the results.
If nothing is found, say so clearly and suggest a different name or vibe to try.
Keep answers clear and friendly, and use short lists when you recommend several places."""

project_id = (
    os.environ.get("WATSONX_AI_PROJECT_ID")
    or os.environ.get("WATSONX_PROJECT_ID")
)


# Which LLM runs the agent.
# "watsonx" is the setup used in the IBM lab. "ollama" runs a local model for free.
# If no watsonx key is set, the app falls back to Ollama automatically.
LLM_PROVIDER = os.environ.get(
    "LLM_PROVIDER",
    "watsonx" if os.environ.get("WATSONX_APIKEY") else "ollama",
).lower()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")


# Initializing the LLM (the only place the model plugs into the ReAct loop)
def make_model():
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        # The model must support tool calling, e.g. qwen2.5 or llama3.1
        return ChatOllama(model=OLLAMA_MODEL, temperature=0.7)

    from langchain_ibm import ChatWatsonx

    return ChatWatsonx(
        model_id="ibm/granite-4-h-small",
        url="https://us-south.ml.cloud.ibm.com",
        project_id=project_id,
        params={"temperature": 0.7},
    )


def to_text(content) -> str:
    """Gradio 6 stores chat messages as a list of content blocks,
    e.g. [{"type": "text", "text": "..."}]. Turn any of those formats into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "")
    if isinstance(content, (list, tuple)):
        return " ".join(to_text(part) for part in content).strip()
    return str(content or "")


# MCP Host: ReAct Agent Loop
def short(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


def fmt_args(args: dict) -> str:
    return ", ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}" for k, v in (args or {}).items())


async def run_agent(user_message: str, history: list):
    """Connect to the MCP server, discover tools, and run a ReAct loop.
    Yields events as it goes so the UI can show each step:
    ("connected", [tool names]), ("tool_call", name, args),
    ("tool_result", name, output), ("final", text)."""
    transport = PythonStdioTransport(script_path=SERVER_SCRIPT)

    async with Client(transport) as client:
        # Discover available tools from the MCP server
        mcp_tools = await client.list_tools()
        yield ("connected", [t.name for t in mcp_tools])

        # Convert MCP tool schemas to OpenAI-style tool definitions for the LLM
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema,
                },
            }
            for t in mcp_tools
        ]

        model = make_model().bind_tools(openai_tools)

        # Build the message list from chat history and the new user message.
        # Tool-step bubbles (messages with a metadata title) are UI only, so skip them.
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for msg in history:
            if (msg.get("metadata") or {}).get("title"):
                continue
            role = msg.get("role", "")
            content = to_text(msg.get("content", ""))
            if role == "user" and content:
                messages.append(HumanMessage(content=content))
            elif role == "assistant" and content:
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=user_message))

        # ReAct loop: call tools until the LLM returns a plain text reply
        for _ in range(10):
            response = await model.ainvoke(messages)
            messages.append(response)

            # No tool calls means the LLM is done, so return the final response
            if not response.tool_calls:
                raw = response.content
                if isinstance(raw, list):
                    raw = " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
                yield ("final", str(raw))
                return

            # Execute each tool call via the MCP server and feed results back
            for tool_call in response.tool_calls:
                yield ("tool_call", tool_call["name"], tool_call["args"])
                result = await client.call_tool(tool_call["name"], tool_call["args"])
                tool_output = " ".join(
                    item.text if hasattr(item, "text") else str(item)
                    for item in result.content
                ) if result.content else "(no result)"
                yield ("tool_result", tool_call["name"], tool_output)
                messages.append(ToolMessage(content=tool_output, tool_call_id=tool_call["id"]))

        yield ("final", "I wasn't able to complete that request. Please try again.")


# Gradio Event Handler: shows every agent step as a collapsible bubble
async def handle_chat(user_message, history):
    if history is None:
        history = []
    if not user_message or not user_message.strip():
        yield history
        return

    past = list(history)
    history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": "Connecting to the MCP server...",
         "metadata": {"title": "🔌 MCP client", "status": "pending"}},
    ]
    yield history

    async for event in run_agent(user_message, past):
        kind = event[0]
        if kind == "connected":
            history[-1] = {"role": "assistant",
                           "content": "Tools discovered: " + ", ".join(event[1]),
                           "metadata": {"title": "🔌 Connected to MCP server", "status": "done"}}
        elif kind == "tool_call":
            history.append({"role": "assistant",
                            "content": "Waiting for the MCP server...",
                            "metadata": {"title": f"🛠️ Agent called {event[1]}({fmt_args(event[2])})",
                                         "status": "pending"}})
        elif kind == "tool_result":
            history[-1] = {"role": "assistant",
                           "content": "Result: " + short(event[2]),
                           "metadata": {"title": history[-1]["metadata"]["title"], "status": "done"}}
        elif kind == "final":
            history.append({"role": "assistant", "content": event[1]})
        yield history


# Gradio Interface
with gr.Blocks(title="Connoisseur Companion") as demo:
    gr.Markdown("# Connoisseur Companion\nYour AI guide to California's restaurant scene. Ask me about restaurants by name, cuisine, or vibe!")

    chatbot = gr.Chatbot(height=500, latex_delimiters=[])  # prices like $$$$ are not math
    msg_input = gr.Textbox(
        label="Ask about restaurants",
        placeholder='e.g., "Find me a moody spot in DTLA" or "Tell me about Sakura Garden"',
    )

    with gr.Row():
        btn1 = gr.Button("Find moody restaurants", size="sm")
        btn2 = gr.Button("Tell me about Iron & Embers", size="sm")
        btn3 = gr.Button("Zen dining in Little Tokyo?", size="sm")

    # Grab the question and clear the box first, then run the agent.
    # (Two separate submit handlers would race each other.)
    pending = gr.State("")
    msg_input.submit(lambda m: ("", m), [msg_input], [msg_input, pending]).then(
        handle_chat, [pending, chatbot], [chatbot]
    )

    btn1.click(handle_chat, [gr.State("Find me some moody restaurants"), chatbot], [chatbot])
    btn2.click(handle_chat, [gr.State("Tell me about Iron & Embers"), chatbot], [chatbot])
    btn3.click(handle_chat, [gr.State("What's a zen dining experience in Little Tokyo?"), chatbot], [chatbot])


# Launch the App
if __name__ == "__main__":
    print(f"Starting Connoisseur Companion (LLM: {LLM_PROVIDER})...")
    demo.launch(
        # A public gradio.live link is optional: set SHARE=1 to create one
        share=os.environ.get("SHARE") == "1",
        theme=gr.themes.Soft(),
    )

