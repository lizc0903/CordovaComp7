"""NASA Solar System research agent (Competency 7).

A hand-written agent loop (no frameworks) around a local qwen3 model in Ollama.
The agent searches a small collection of NASA pages, can calculate and convert
units, cites its sources, and stops safely when it hits a limit.

Run all test tasks:   .venv\\Scripts\\python agent.py
Run one question:     .venv\\Scripts\\python agent.py "How many moons does Mars have?"
"""
import ast
import json
import math
import operator
import re
import sys
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import ollama

MODEL = "qwen3:1.7b"
BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "docs"
TASKS_FILE = BASE_DIR / "tasks.json"
LOG_DIR = BASE_DIR / "trajectories"

# Limits so the agent can never run forever
MAX_STEPS = 8            # model decisions per task
MAX_TOOL_ERRORS = 3      # failed or rejected tool calls before giving up
MAX_MODEL_RETRIES = 2    # retries if the model call itself fails
MAX_NO_SEARCH_RETRIES = 2  # FIX: times we reject an answer that skipped the search
CONTEXT_CHAR_LIMIT = 6000  # rough cap on tool-result text kept in context
KEEP_RECENT_RESULTS = 3    # newest tool results kept in full; older ones get shortened

SYSTEM_PROMPT = """You are a research assistant for NASA's education outreach team.
Answer questions about the solar system using ONLY the NASA documents you find with the search_documents tool.

Rules:
- Search before answering. Search once for each planet or fact you need.
- Use calculate or convert_units for any math. Do not do math in your head.
- If the documents don't contain the answer, say so clearly. Do not guess or use outside knowledge
  unless you clearly label it as "outside information".
- End every answer with a "Sources:" line listing the NASA page URL(s) you used.
- Keep the final answer short and clear for students."""


# ---------- Documents and retrieval ----------

def load_documents():
    """Read each docs/*.md file. The top of each file has: # Title, Source:, Retrieved:."""
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = re.search(r"^#\s*(.+)$", text, re.MULTILINE)
        source = re.search(r"^Source:\s*(\S+)", text, re.MULTILINE)
        docs.append({
            "file": path.name,
            "title": title.group(1).strip() if title else path.stem,
            "url": source.group(1).strip() if source else "unknown",
            "text": text,
        })
    return docs


def chunk_document(doc, max_chars=700):
    """Split a document into chunks of whole paragraphs, about max_chars long."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc["text"]) if p.strip()]
    # skip the header lines (title, source, retrieved, credit)
    paragraphs = [p for p in paragraphs if not re.match(r"^(#|Source:|Retrieved:)", p)]
    chunks, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) > max_chars:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{para}".strip()
    if current:
        chunks.append(current)
    return [
        {"id": f"{doc['file']}#{i}", "title": doc["title"], "url": doc["url"], "text": c}
        for i, c in enumerate(chunks)
    ]


STOPWORDS = set("""a an and are as at be by for from has have how in is it its of on or
that the this to was what when where which who why will with does do than more many much
about there their they you your planet planets""".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def build_index():
    chunks = []
    for doc in load_documents():
        chunks.extend(chunk_document(doc))
    for chunk in chunks:
        # title words count extra so "Mars" questions find the Mars page first
        chunk["tokens"] = tokenize(chunk["text"]) + tokenize(chunk["title"]) * 3
    return chunks


INDEX = build_index()


def search_documents(query, max_results=2):
    """Keyword search: score each chunk by how many query words it contains."""
    query_words = set(tokenize(query))
    if not query_words:
        raise ValueError("query has no searchable words")
    scored = []
    for chunk in INDEX:
        score = sum(math.log(1 + chunk["tokens"].count(w)) for w in query_words)
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = [
        {"source_url": c["url"], "title": c["title"], "chunk_id": c["id"], "text": c["text"][:500]}
        for _, c in scored[:max_results]
    ]
    if not results:
        return {"results": [], "note": "No matching passages found in the NASA documents."}
    return {"results": results}


# ---------- Calculator and unit converter ----------

ALLOWED_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def safe_eval(node):
    """Evaluate +, -, *, /, ** on numbers only. Anything else is rejected (no eval())."""
    if isinstance(node, ast.Expression):
        return safe_eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPS:
        return ALLOWED_OPS[type(node.op)](safe_eval(node.left), safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_OPS:
        return ALLOWED_OPS[type(node.op)](safe_eval(node.operand))
    raise ValueError("Only numbers and + - * / ** ( ) are allowed")


def calculate(expression):
    """Calculate a simple math expression like '43440.7 / 36183.7'."""
    cleaned = expression.replace(",", "")  # allow numbers like 142,000,000
    if len(cleaned) > 200:
        raise ValueError("expression is too long")
    result = safe_eval(ast.parse(cleaned, mode="eval"))
    return {"expression": expression, "result": round(result, 4)}


LENGTH_IN_KM = {"km": 1.0, "mi": 1.609344, "au": 149_597_870.7}


def convert_units(value, from_unit, to_unit):
    """Convert lengths (km, mi, au) or temperatures (C, F)."""
    if from_unit in LENGTH_IN_KM and to_unit in LENGTH_IN_KM:
        result = value * LENGTH_IN_KM[from_unit] / LENGTH_IN_KM[to_unit]
    elif (from_unit, to_unit) == ("F", "C"):
        result = (value - 32) * 5 / 9
    elif (from_unit, to_unit) == ("C", "F"):
        result = value * 9 / 5 + 32
    elif from_unit == to_unit:
        result = value
    else:
        raise ValueError(f"Can't convert {from_unit} to {to_unit}")
    return {"value": value, "from_unit": from_unit, "result": round(result, 4), "to_unit": to_unit}


# ---------- Approved tools: registry, schemas, validation ----------

UNITS = ["km", "mi", "au", "C", "F"]

TOOLS = {
    "search_documents": {
        "function": search_documents,
        "params": {"query": {"type": "string", "required": True}},
    },
    "calculate": {
        "function": calculate,
        "params": {"expression": {"type": "string", "required": True}},
    },
    "convert_units": {
        "function": convert_units,
        "params": {
            "value": {"type": "number", "required": True},
            "from_unit": {"type": "string", "required": True, "allowed": UNITS},
            "to_unit": {"type": "string", "required": True, "allowed": UNITS},
        },
    },
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_documents",
        "description": "Search the NASA solar system documents. Returns up to 3 passages with their source URLs. Search one planet or topic at a time.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, e.g. 'Jupiter radius'"}},
            "required": ["query"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Calculate a math expression using numbers and + - * / ** ( ). Example: '43440.7 / 36183.7'",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string"}},
            "required": ["expression"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "convert_units",
        "description": "Convert a distance between km, mi, and au, or a temperature between C and F.",
        "parameters": {"type": "object", "properties": {
            "value": {"type": "number"},
            "from_unit": {"type": "string", "enum": UNITS},
            "to_unit": {"type": "string", "enum": UNITS}},
            "required": ["value", "from_unit", "to_unit"], "additionalProperties": False}}},
]


class ToolRequestError(Exception):
    """The model asked for something we won't run."""


def type_ok(value, expected):
    if expected == "string":
        return type(value) is str and value.strip() != ""
    if expected == "number":
        return type(value) in (int, float)
    return False


def validate_tool_call(name, arguments):
    if name not in TOOLS:
        raise ToolRequestError(f"Unknown tool '{name}'. Allowed tools: {list(TOOLS)}")
    if not isinstance(arguments, Mapping):
        raise ToolRequestError("Arguments must be a set of named values")
    params = TOOLS[name]["params"]
    extra = set(arguments) - set(params)
    if extra:
        raise ToolRequestError(f"Unexpected argument(s): {sorted(extra)}")
    clean = {}
    for param, rule in params.items():
        if param not in arguments:
            if rule["required"]:
                raise ToolRequestError(f"Missing required argument '{param}'")
            continue
        value = arguments[param]
        if not type_ok(value, rule["type"]):
            raise ToolRequestError(f"Argument '{param}' must be a {rule['type']}, got {value!r}")
        if "allowed" in rule and value not in rule["allowed"]:
            raise ToolRequestError(f"Argument '{param}' must be one of {rule['allowed']}, got {value!r}")
        clean[param] = value
    return clean


def execute_tool_call(name, arguments):
    """Validate, then run. Never raises. Returns (ok, result_dict)."""
    try:
        clean = validate_tool_call(name, arguments)
    except ToolRequestError as err:
        return False, {"error": f"Rejected: {err}"}
    try:
        return True, TOOLS[name]["function"](**clean)
    except Exception as err:
        return False, {"error": f"{type(err).__name__}: {err}"}


# ---------- Context management ----------

def shorten_result(result_text, limit=300):
    return result_text if len(result_text) <= limit else result_text[:limit] + " ...[shortened]"


def build_context(system, task, rounds, memory):
    """Build the messages the model sees on this step.

    rounds = list of exchanges, each [assistant tool request, tool result, tool result, ...]

    - The system prompt and the original task are always kept.
    - A short memory note lists the pages and results found so far.
    - The newest KEEP_RECENT_RESULTS exchanges keep their full tool results.
    - Older tool results are shortened, and the oldest exchanges are dropped
      if the context gets too long, so it can't grow without limit.
    """
    kept = []
    for i, rnd in enumerate(rounds):
        is_recent = i >= len(rounds) - KEEP_RECENT_RESULTS
        kept.append([m if (m["role"] != "tool" or is_recent)
                     else {**m, "content": shorten_result(m["content"])} for m in rnd])

    def size(rnds):
        return sum(len(str(m.get("content") or "")) for rnd in rnds for m in rnd)

    dropped = 0
    while size(kept) > CONTEXT_CHAR_LIMIT and len(kept) > 1:  # always keep the newest exchange
        kept.pop(0)
        dropped += 1

    system_text = system
    if memory:
        system_text += "\n\nMemory from earlier steps (may be shortened):\n" + "\n".join(f"- {m}" for m in memory[-10:])
    if dropped:
        system_text += f"\n({dropped} older step(s) were removed to save space.)"

    messages = [{"role": "system", "content": system_text}, {"role": "user", "content": task}]
    for rnd in kept:
        messages.extend(rnd)
    return messages


# ---------- The agent loop ----------

def clean_answer(text):
    text = text or ""
    if "</think>" in text:  # hide leftover qwen3 reasoning
        text = text.split("</think>")[-1]
    return text.strip()


def call_model(messages):
    """Ask the model what to do next. Retries if the call fails."""
    last_error = None
    for attempt in range(1 + MAX_MODEL_RETRIES):
        try:
            return ollama.chat(model=MODEL, messages=messages, tools=TOOL_SCHEMAS, think=False), attempt
        except Exception as err:
            last_error = err
            time.sleep(2)
    raise RuntimeError(f"Model call failed after {1 + MAX_MODEL_RETRIES} attempts: {last_error}")


def run_agent(task, task_id="adhoc"):
    trajectory = {
        "task_id": task_id,
        "task": task,
        "model": MODEL,
        "started": datetime.now().isoformat(timespec="seconds"),
        "steps": [],
        "status": None,
        "final_answer": None,
        "sources_retrieved": [],
    }
    rounds = []         # each exchange: assistant tool request + tool results
    memory = []         # short notes kept even when old exchanges are trimmed
    tool_errors = 0
    sources = []        # URLs actually returned by search_document
    no_search_retries = 0  # count of times we reject an answer that skipped the search

    for step in range(1, MAX_STEPS + 1):
        # 1. OBSERVE: build the current context
        messages = build_context(SYSTEM_PROMPT, task, rounds, memory)
        record = {"step": step, "context_messages": len(messages),
                  "context_chars": sum(len(str(m.get("content") or "")) for m in messages)}

        # 2. DECIDE: ask the model
        try:
            response, retries = call_model(messages)
        except RuntimeError as err:
            record["decision"] = "model_error"
            record["error"] = str(err)
            trajectory["steps"].append(record)
            trajectory["status"] = "failed: model unavailable"
            break
        record["model_retries"] = retries
        msg = response.message
        tool_calls = msg.tool_calls or []

        # 3a. No tool requested: the model is trying to give a final answer
        if not tool_calls:
            answer = clean_answer(msg.content)
            # FIX: reject answers that weren't based on a document search
            if not sources and no_search_retries < MAX_NO_SEARCH_RETRIES:
                no_search_retries += 1
                record["decision"] = "answer_rejected_no_search"
                record["answer"] = answer
                trajectory["steps"].append(record)
                memory.append("Your last answer was REJECTED because you did not call the search_documents tool. "
                              "Call search_documents first, then answer using only what it returns.")
                continue
            record["decision"] = "final_answer"
            record["answer"] = answer
            trajectory["steps"].append(record)
            if sources:
                answer += "\n\nVerified sources (from search results): " + ", ".join(sources)
                trajectory["status"] = "success"
            else:
                answer += "\n\nWarning: this answer was NOT checked against the NASA documents."
                trajectory["status"] = "unverified: model never searched the documents"
            trajectory["final_answer"] = answer
            break
        # 3b. ACT: run each requested tool
        record["decision"] = "tool_calls"
        record["tool_calls"] = []
        rnd = [{"role": "assistant", "content": msg.content or "",
                "tool_calls": [{"function": {"name": c.function.name,
                                             "arguments": dict(c.function.arguments or {})}}
                               for c in tool_calls]}]
        for call in tool_calls:
            name = call.function.name
            args = dict(call.function.arguments or {}) if isinstance(call.function.arguments, Mapping) else call.function.arguments
            ok, result = execute_tool_call(name, args)
            if not ok:
                tool_errors += 1
            if ok and name == "search_documents":
                found = [r["source_url"] for r in result.get("results", [])]
                for url in found:
                    if url not in sources:
                        sources.append(url)
                memory.append(f"search '{args.get('query')}' -> {found or 'nothing found'}")
            elif ok:
                memory.append(f"{name}({args}) -> {result.get('result')}")
            else:
                memory.append(f"{name}({args}) failed: {result.get('error')}")
            result_text = json.dumps(result)
            # 4. RECORD: save what happened
            record["tool_calls"].append({
                "tool": name, "arguments": args, "ok": ok,
                "result_preview": shorten_result(result_text, 400),
            })
            rnd.append({"role": "tool", "content": result_text, "tool_name": name})
        rounds.append(rnd)
        trajectory["steps"].append(record)

        # 5. CHECK LIMITS
        if tool_errors >= MAX_TOOL_ERRORS:
            trajectory["status"] = f"stopped: {tool_errors} tool errors"
            break
    else:
        trajectory["status"] = f"stopped: reached {MAX_STEPS} steps without a final answer"

    if trajectory["final_answer"] is None:
        trajectory["final_answer"] = ("I couldn't complete this task safely. "
                                      f"Reason: {trajectory['status']}.")
    trajectory["sources_retrieved"] = sources
    trajectory["finished"] = datetime.now().isoformat(timespec="seconds")
    save_and_print(trajectory)
    return trajectory


# ---------- Logging ----------

def save_and_print(trajectory):
    LOG_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = LOG_DIR / f"{stamp}_{trajectory['task_id']}.json"
    path.write_text(json.dumps(trajectory, indent=2, default=str), encoding="utf-8")

    print("=" * 78)
    print(f"TASK {trajectory['task_id']}: {trajectory['task']}")
    for s in trajectory["steps"]:
        print(f"  Step {s['step']} (context: {s['context_messages']} msgs, {s['context_chars']} chars)"
              f" -> {s['decision']}")
        for c in s.get("tool_calls", []):
            status = "ok" if c["ok"] else "ERROR"
            print(f"      {c['tool']}({c['arguments']}) [{status}]")
            print(f"        {c['result_preview'][:200]}")
        if s.get("error"):
            print(f"      {s['error']}")
    print(f"STATUS: {trajectory['status']}")
    print(f"ANSWER: {trajectory['final_answer']}")
    print(f"SOURCES RETRIEVED: {trajectory['sources_retrieved']}")
    print(f"(log saved to {path.name})")


# ---------- Main ----------

def main():
    print(f"Loaded {len(INDEX)} chunks from {len(load_documents())} NASA documents.")
    if len(sys.argv) > 1:
        run_agent(" ".join(sys.argv[1:]))
        return
    tasks = json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    for t in tasks:
        run_agent(t["task"], t["id"])


if __name__ == "__main__":
    main()