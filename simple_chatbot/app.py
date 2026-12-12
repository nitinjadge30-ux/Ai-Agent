import asyncio
import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Nitin's Chatbot")

SYSTEM_PROMPT = (
    "You are Nitin's Chatbot, a helpful, concise, and friendly AI assistant. "
    "You can answer general questions as well as help with food, nutrition, calories, "
    "and healthy meal planning."
)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]


def clean_env(name: str, default: str = "") -> str:
    val = os.getenv(name, default).strip().strip('"').strip("'")
    if val.startswith("[") and "](" in val and val.endswith(")"):
        val = val.split("](", 1)[1][:-1]
    return val


def _call_gemini(api_key: str, model: str, payload: Dict[str, Any]) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(status_code=exc.code, detail=err_body)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    candidates = body.get("candidates") or []
    if not candidates:
        raise HTTPException(status_code=500, detail=f"Empty Gemini response: {body}")

    parts = candidates[0].get("content", {}).get("parts") or []
    texts = [p["text"] for p in parts if "text" in p and not p.get("thought")]
    return "\n".join(texts).strip() or "No response generated."


@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    api_key = clean_env("GEMINI_API_KEY") or clean_env("OPENAI_API_KEY")
    if not api_key or api_key == "PASTE_YOUR_GEMINI_AISTUDIO_KEY_HERE":
        raise HTTPException(
            status_code=500,
            detail="API key is not configured. Set OPENAI_API_KEY (or GEMINI_API_KEY) in Render Environment Variables.",
        )

    model = clean_env("OPENAI_DEFAULT_MODEL", "gemini-2.5-flash")

    contents: List[Dict[str, Any]] = []
    for m in req.messages[-20:]:
        text = m.content.strip()
        if not text:
            continue
        role = "model" if m.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": text}]})

    if not contents:
        raise HTTPException(status_code=400, detail="Empty message")

    payload: Dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
    }

    reply = await asyncio.to_thread(_call_gemini, api_key, model, payload)
    return {"reply": reply, "model": model}


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nitin's Chatbot</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --user-bg: #2563eb;
      --bot-bg: #1e293b;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100dvh;
      display: flex;
      flex-direction: column;
    }
    header {
      padding: 14px 20px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    header h1 { font-size: 1.1rem; font-weight: 600; }
    header span { font-size: 0.8rem; color: var(--muted); }
    .clear-btn {
      background: transparent;
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.85rem;
    }
    .clear-btn:hover { color: var(--text); border-color: var(--text); }
    #chat {
      flex: 1;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      max-width: 820px;
      width: 100%;
      margin: 0 auto;
    }
    .msg {
      max-width: 80%;
      padding: 12px 16px;
      border-radius: 14px;
      line-height: 1.5;
      white-space: pre-wrap;
      word-wrap: break-word;
      font-size: 0.95rem;
    }
    .msg.user {
      align-self: flex-end;
      background: var(--user-bg);
      color: #fff;
      border-bottom-right-radius: 4px;
    }
    .msg.assistant {
      align-self: flex-start;
      background: var(--bot-bg);
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
    }
    .msg.error {
      align-self: center;
      background: #450a0a;
      border: 1px solid #dc2626;
      color: #fecaca;
      max-width: 90%;
    }
    form {
      padding: 14px 20px;
      background: var(--panel);
      border-top: 1px solid var(--border);
    }
    .input-wrap {
      max-width: 820px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
    }
    textarea {
      flex: 1;
      resize: none;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      font-family: inherit;
      font-size: 0.95rem;
      min-height: 46px;
      max-height: 140px;
      outline: none;
    }
    textarea:focus { border-color: var(--accent); }
    button[type="submit"] {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 10px;
      padding: 0 20px;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.95rem;
    }
    button[type="submit"]:hover { background: var(--accent-hover); }
    button[type="submit"]:disabled { opacity: 0.5; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Nitin's Chatbot</h1>
      <span>Powered by Gemini 2.5 Flash</span>
    </div>
    <button class="clear-btn" onclick="clearChat()">New Chat</button>
  </header>

  <main id="chat">
    <div class="msg assistant">Hi! I'm Nitin's Chatbot. Ask me anything!</div>
  </main>

  <form id="form">
    <div class="input-wrap">
      <textarea id="input" rows="1" placeholder="Type your message... (Enter to send, Shift+Enter for new line)"></textarea>
      <button type="submit" id="sendBtn">Send</button>
    </div>
  </form>

  <script>
    const chatEl = document.getElementById("chat");
    const formEl = document.getElementById("form");
    const inputEl = document.getElementById("input");
    const sendBtn = document.getElementById("sendBtn");
    let messages = [];

    function appendMessage(role, text) {
      const div = document.createElement("div");
      div.className = "msg " + role;
      div.textContent = text;
      chatEl.appendChild(div);
      chatEl.scrollTop = chatEl.scrollHeight;
      return div;
    }

    function clearChat() {
      messages = [];
      chatEl.innerHTML = '<div class="msg assistant">Hi! I\\'m Nitin\\'s Chatbot. Ask me anything!</div>';
    }

    inputEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        formEl.requestSubmit();
      }
    });

    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = inputEl.value.trim();
      if (!text) return;

      inputEl.value = "";
      messages.push({ role: "user", content: text });
      appendMessage("user", text);

      const typingEl = appendMessage("assistant", "Thinking...");
      sendBtn.disabled = true;

      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ messages }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Request failed");
        }
        typingEl.textContent = data.reply;
        messages.push({ role: "assistant", content: data.reply });
      } catch (err) {
        typingEl.className = "msg error";
        typingEl.textContent = "Error: " + err.message;
      } finally {
        sendBtn.disabled = false;
        inputEl.focus();
      }
    });
  </script>
</body>
</html>
"""


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def index():
    return HTML_PAGE
