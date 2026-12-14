# NASA Solar System Research Agent

Elizabeth Cordova – Competency 7

An AI agent that answers multi-step questions about the solar system using 9 NASA Science pages. It searches the pages, does math, cites its sources, and stops safely when it can't finish. I built the agent loop myself, with no frameworks (no LangChain, CrewAI, or AutoGen).

## Model and setup

- **Model:** qwen3:4b through Ollama
- **Python package:** ollama

1. Install Ollama and run `ollama pull qwen3:4b`
2. `py -m venv .venv`
3. `.venv\Scripts\python -m pip install -r requirements.txt`
4. Run all tasks: `.venv\Scripts\python agent.py`
5. Ask one question: `.venv\Scripts\python agent.py "How many moons does Mars have?"`

## Documents

The `docs` folder has the article text from 9 NASA Science pages (Solar System, Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune). Each file starts with the page title, source URL, and retrieval date. Menus and other page extras were removed. All content is from NASA Science (science.nasa.gov).

## How the agent works

Each step of the loop:
1. **Observe:** build the context (task + recent results + a short memory)
2. **Decide:** ask the model what to do next
3. **Act:** run the tool it asks for (after checking the request is valid)
4. **Record:** save the step to the trajectory log
5. **Check limits:** stop if the task is done or a limit is reached

**Tools:**
- `search_documents`: finds matching passages and their NASA source URL
- `calculate`: safe math (numbers and + - * / only)
- `convert_units`: km, miles, AU, and °C/°F

**Retrieval:** each page is split into chunks of about 700 characters. Every chunk keeps its source URL, so answers can cite the right NASA page.

**Context management:** the task is always kept. The newest results stay in full, older results get shortened, and the oldest steps are dropped if the context gets too long. A short memory keeps key findings.

**Limits:** max 8 steps per task, max 3 tool errors, and 2 retries if the model doesn't respond.

## Test tasks (tasks.json)

| Task | Type |
|---|---|
| T1: Jupiter vs Saturn size | Comparison + calculation |
| T2: Mars distance in miles and km | Unit conversion |
| T3: Mercury vs Venus temperature | Comparison |
| T4: Mars day vs Earth day in minutes | Calculation |
| T5: Astronauts on Mars | Can't be answered from the documents |

Full logs for every run are in the `trajectories` folder.

## Problem I found

**The agent was very slow.** The first two tasks took about an hour. In task T2, the context reached **15,448 characters** in one step. The agent searched several times in one step, and each search returned 3 long passages. My context limit only shortened **older** steps, not the newest one, so it didn't help. A small model gets much slower with a big context.

**Type of failure:** a **context** problem (too much text), made worse by **retrieval** (a Mars question also pulled in the Jupiter and Mercury pages).

**From the customer's view:** a student would wait several minutes for a simple answer.

I also noticed that for "How many moons does Mars have?", the top search result was about Mars's **seasons**, not its moons. The model still got the right answer from the other results, but it shows the keyword search isn't perfect.

## My fix

I changed the search to return **2 shorter passages** (500 characters max) instead of 3 long ones.

**Result:** [fill in: for example, "The full run took about __ minutes instead of an hour, and the largest context was __ characters."]

## Results after the fix

[fill in: 1–2 lines on how the 5 tasks went, especially whether T5 said the documents don't answer it]
