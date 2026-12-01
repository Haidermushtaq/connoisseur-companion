# Connoisseur Companion

An AI agent that recommends California restaurants. You ask in plain English, something like "I want a moody place for a date night in LA", and the agent decides which tools to call on an MCP server, reads what comes back, and answers from the real data.

This is my capstone for the **IBM RAG and Agentic AI Professional Certificate** on Coursera. I built it one lab at a time across the 10 courses, and the final project scored 60/60. Every stage is still in this repo, from the first notebook that turns messy text into JSON to the MCP agent app at the end.

<!-- VIDEO: on github.com, edit this README and drag portfolio/connoisseur_companion_demo.mp4 onto this line. GitHub turns it into a link that plays inline. Then delete this comment. -->

![Demo of the agent calling MCP tools](portfolio/demo.gif)

The full 49 second video is at [`portfolio/connoisseur_companion_demo.mp4`](portfolio/connoisseur_companion_demo.mp4).

## What you see in the demo

Every reply shows the agent's work above the answer, as small collapsible steps:

```
> Connected to MCP server
    Tools discovered: get_restaurant_info, recommend_by_vibe, get_review
> Agent called recommend_by_vibe(vibe="moody")
    Result: { "vibe_searched": "moody", "structured_matches": [ { "name": "Iron & Embers", ...
Here are some moody spots in Los Angeles: 1. Iron & Embers ...
```

I added these steps after recording the first version of the video. A plain chat screenshot looks like any chatbot, and nobody can tell an agent is picking tools behind it. With the steps visible you can watch the ReAct loop happen. In the demo the agent picks `recommend_by_vibe` for the first question and `get_review` for the follow-up, and nothing in the code tells it which one to use.

## How it works

![Architecture](portfolio/architecture.png)

1. `app.py` starts the MCP server (`server.py`) as a subprocess and talks to it over stdio.
2. It asks the server what it offers. The answer is three tools (`get_restaurant_info`, `recommend_by_vibe`, `get_review`) and one resource (`culinary-map://california`).
3. The tool schemas get bound to the LLM with LangChain's `bind_tools`. The agent has no hardcoded tool list, so a new tool on the server shows up in the agent automatically.
4. Then the ReAct loop runs. The model either answers or asks for a tool call. If it asks, the app runs that call on the MCP server, hands the result back as a `ToolMessage`, and asks the model again. It stops after 10 rounds so a confused model can't loop forever.
5. Gradio streams each step into the chat while it happens.

The LLM runs on my laptop through Ollama (`qwen2.5:7b`), so the app works offline and costs nothing to run. If you set `WATSONX_APIKEY`, it switches to IBM watsonx Granite, which is what the course lab used.

## The rest of the project

The agent app is the last stage. The labs before it built a full food recommendation pipeline:

1. Messy text becomes clean data. 210 free-text restaurant descriptions turn into validated JSON (name, cuisine, rating, price, signature dishes, vibe and more), using a one-shot prompt, a Pydantic schema, and an LLM repair step for output that fails validation.
2. A vision model writes captions for 109 recipe photos and for user review images, so pictures can be searched like text.
3. Restaurant articles are embedded with `all-MiniLM-L6-v2` and food images with CLIP (`openai/clip-vit-base-patch32`). Both go into ChromaDB.
4. Search runs on that index with metadata filters (location, price, rating). Text and image scores are then fused with tunable weights for the final ranking.
5. Six agents share one state and run as a workflow: User Profile Generator, RAG Retriever, Food Trend Analyst, Food Style Expert, Nutrition Expert and Recommendation Expert.
6. A Gradio chatbot classifies intent (restaurant, recipe, both, clarification, database) and pulls preferences out of normal sentences.
7. Then MCP. The server exposes the data. The client handles discovery plus the two client callbacks: roots, which limits the server's file access to the project folder, and sampling, which runs LLM calls for the server through the Anthropic API. The host is the agent app above.

## Tech stack

| Area | Tools |
| --- | --- |
| LLMs | Ollama `qwen2.5:7b` (local), IBM watsonx.ai (Granite, Llama 4 Maverick for vision), Anthropic Claude (MCP sampling) |
| Agents | LangChain tool calling, ReAct loop, multi-agent workflow with shared state |
| Tool protocol | MCP with FastMCP 3.1 (stdio transport, tools, resources, roots, sampling) |
| Vector database | ChromaDB |
| Embeddings | Sentence Transformers (MiniLM), CLIP |
| Validation | Pydantic |
| UI | Gradio 6 |

## Run it on your machine

You need Python 3.10 or newer and [Ollama](https://ollama.com/download). I run it on a MacBook. Linux should work the same way.

```bash
git clone https://github.com/Haidermushtaq/connoisseur-companion.git
cd connoisseur-companion
bash run_local.sh
```

The script does five things: finds a usable Python, creates `.venv` and installs `requirements.txt`, starts Ollama and downloads `qwen2.5:7b` if you don't have it (about 4.7 GB, one time), checks that the MCP server answers, and launches the app. Then open http://127.0.0.1:7860.

Questions worth trying:

- I want a moody place for a date night in Los Angeles. Any ideas?
- What did the reviewer say about Iron & Embers?
- Tell me about Sakura Garden

The first answer takes a while because Ollama has to load the model into memory. After that, replies took around 20 seconds on my machine.

To try the MCP server without any LLM:

```bash
cd src/mcp_server
python test_client.py   # starts server.py over stdio and calls get_restaurant_info
python client.py        # calls all three tools, then lists tools, resources and roots
```

`client.py` uses an Anthropic key for the sampling demo. Copy `.env.example` to `.env` and fill in what you need. `.env` is in `.gitignore`, so your keys stay on your machine.

### The notebooks

The notebooks in `notebooks/` were written inside the IBM Skills Network lab, where watsonx.ai access is built in. To run them somewhere else you need your own watsonx credentials, and the packages in `requirements-notebooks.txt`. The recipe images (about 200 MB) are not in this repo.

## Project structure

```
connoisseur-companion/
├── data/
│   ├── raw/                source data: restaurant text, recipes, user reviews
│   └── processed/          LLM-structured restaurants, captioned recipes and reviews
├── notebooks/              one notebook per lab, in build order (M1L1 to M3L3)
├── src/
│   ├── restaurant_data_management.py   CLI to add and delete restaurants, with tests
│   └── mcp_server/
│       ├── server.py       FastMCP server: 1 resource, 3 tools
│       ├── client.py       MCP client with roots and sampling callbacks
│       ├── test_client.py  quick check that the server answers
│       └── app.py          the agent app (Gradio + ReAct loop)
├── portfolio/              demo video, GIF, architecture diagram, script that builds the video
├── screenshots/            one screenshot per lab
├── run_local.sh            one command setup and launch
├── requirements.txt        packages for the agent app
└── requirements-notebooks.txt   packages the notebooks used in the lab
```

## Build stages

| Stage | Where | What I built |
| --- | --- | --- |
| M1L1 | `M1L1_structure_text_data` | Text to JSON extraction with validation and auto repair |
| M1L2 | `M1L2_Process_Multimodal_Data_with_LLMs` | Image captioning for recipes and reviews |
| M1L3 | `src/restaurant_data_management.py` | Command line data manager with backups and unit tests |
| M2L1 | `M2L1_multimodal_vector_index` | ChromaDB index for text and images |
| M2L2 | `M2L2_similarity_retrieval` | Similarity search with metadata filters |
| M2L3 | `M2L3_multimodal_fusion_ranking` | Text and image score fusion and reranking |
| M3L1 | `M3L1_design_specialized_agents` | Roles, goals and prompts for six agents |
| M3L2 | `M3L2_multi_agent_system` | Multi-agent workflow with shared state |
| M3L3 | `M3L3_chatbot_interface` | Gradio chatbot with intent classification |
| M4L1 | `src/mcp_server/server.py` | MCP server with one resource and three tools |
| M4L2 | `src/mcp_server/client.py` | MCP client with discovery, roots and sampling |
| M4L3 | `src/mcp_server/app.py` | Agent app with a ReAct loop over the MCP tools |

## Screenshots

From the IBM lab environment, one per stage.

| Structured extraction (M1L1) | Multimodal fusion (M2L3) | Preference extraction (M3L3) |
| --- | --- | --- |
| ![](screenshots/M1L1_structure_for_loop.jpg) | ![](screenshots/M2L3_multimodal_fusion_results.jpg) | ![](screenshots/M3L3_preference_extraction_test.jpg) |

| MCP server (M4L1) | MCP client (M4L2) | Agent app (M4L3) |
| --- | --- | --- |
| ![](screenshots/M4L1_Configure_Tools_Data_MCP_Server.jpg) | ![](screenshots/M4L2_Build_Test_MCP_Client.jpg) | ![](screenshots/M4L3_Design_LLM_MCP_Host.jpg) |

## Problems I ran into

Moving the app from the IBM lab to my laptop broke more than I expected.

- Small local models are picky about tool calling. The first model I tried in Ollama had no tool support in its template, so it just ignored the tools. `qwen2.5:7b` handles them well.
- Gradio 6 changed the chat history format. Messages now come back as a list of content blocks instead of a string, so the second question in a conversation crashed. I added a small `to_text()` helper that flattens the blocks before they reach the LLM.
- I had two submit handlers on the same textbox, one to clear it and one to run the agent. They raced each other, and sometimes the agent got an empty question. Chaining them with `.then()` fixed it.
- Prices like `$$$$` were rendered as LaTeX math. Turning off `latex_delimiters` on the chatbot fixed that.
- The model once said "reviewers describe it as..." without calling `get_review`, so it was inventing. The system prompt tells it to use the tools for every restaurant fact, and with the steps visible I can see right away when it skipped them.

## What's next

- [x] Expose the data and search tools through MCP
- [x] Build an agent that uses the MCP tools (ReAct loop and Gradio)
- [x] Run it fully local with Ollama
- [ ] Put the ChromaDB semantic search behind the MCP server as a fourth tool
- [ ] Connect the M3L3 chatbot to the real multi-agent workflow (the lab version uses mock results)
- [ ] Deploy a public demo on Hugging Face Spaces

## Author

Haider Mushtaq, BS Artificial Intelligence at COMSATS University Islamabad. I build agentic AI systems.

[GitHub](https://github.com/Haidermushtaq) · [LinkedIn](https://www.linkedin.com/in/haider-mushtaq-9b047b2b8)
