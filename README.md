# NASA Solar System Research Agent

Elizabeth Cordova – Competency 7

An AI agent that answers multi-step questions about the solar system using 9 NASA Science pages. It searches the pages, does math, cites its sources, and stops safely when it can't finish. I built the agent loop without frameworks (no LangChain, CrewAI, or AutoGen).

## Model and setup

- **Model:** qwen3:1.7b through Ollama. I started with qwen3:4b, but it took about an hour for 2 tasks and overheated my laptop, so I switched to the 1.7b fallback.
- **Python package:** ollama

1. Install Ollama and run `ollama pull qwen3:1.7b`
2. `py -m venv .venv`
3. `.venv\Scripts\python -m pip install ollama`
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

**Limits:** max 8 steps per task, max 3 tool errors, 2 retries if the model doesn't respond, and 2 rejections if the model answers without searching.

## Test tasks (tasks.json)

| Task | Type |
|---|---|
| T1: Jupiter vs Saturn size | Comparison + calculation |
| T2: Mars distance in miles and km | Unit conversion |
| T3: Mercury vs Venus temperature | Comparison |
| T4: Mars day vs Earth day in minutes | Calculation |
| T5: Astronauts on Mars | Can't be answered from the documents |

Full logs for every run are in the `trajectories` folder.

## Problems I found

**1. Too slow (context problem).** With qwen3:4b, one step's context reached 15,448 characters because each search returned 3 long passages. Two tasks took about an hour. **Fix:** search now returns 2 passages of 500 characters max.

**2. The model skipped the search and made things up (model + agent-loop problem).** With qwen3:1.7b, the model answered every task in Step 1 without searching. It made up NASA links that aren't in my documents and got facts wrong. For example, it said Mercury is hotter than Venus, but my Venus page says Venus is the hottest planet. My agent still marked these as "success" because the loop accepted any answer.

**From the customer's view:** students would get wrong facts with fake sources that look real.

## My fix

The agent now **rejects an answer if no search was done** and tells the model to search first (up to 2 times). It then adds the **real sources from the search results** to the answer. If the model still never searches, the answer is marked **"unverified"** instead of "success."

## Results after the fix

| Task | Searched? | Result |
|---|---|---|
| T1 Jupiter vs Saturn | Yes (after 1 rejection) | Wrong: wrong passage found, size made up |
| T2 Mars distance | Yes | Correct: 142 million miles (228 million km) |
| T3 Mercury vs Venus | No | Marked "unverified" (answer was wrong, but the fix flagged it) |
| T4 Mars vs Earth day | Yes | Correct: about 42 minutes |
| T5 Astronauts on Mars | Yes (after 1 rejection) | Wrong: made up astronauts on Mars |

**2 correct, 1 correctly flagged, 2 wrong.** The fix made the agent search more often and stopped fake sources from being marked "success." But in T5, the model still made up an answer even after searching.

## Problems still left

- **T1:** the Jupiter search returned the magnetosphere section instead of the size section (**retrieval** problem), so the model made up Jupiter's size (**model** problem).
- **T5:** the model invented astronauts on Mars even after searching (**model reasoning** problem). Checking that the answer actually matches the search results would be my next fix.

