#!/usr/bin/env python3
"""
Tokenizer test viewer.

Serves a browser page on port 1234 that tokenizes text with the trained
BPE tokenizer and shows the tokens as colored blocks (same color =
same token). Tokenization runs in this Python process with the
`tokenizers` library, so the output matches exactly what the
pretraining pipeline sees.

Usage:
    .venv/bin/python scripts/test_tokenizer.py
    .venv/bin/python scripts/test_tokenizer.py --port 1234 --tokenizer path/to/tokenizer.json

Then open http://localhost:1234 in the browser.
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_PORT = 1234
DEFAULT_TOKENIZER = (Path(__file__).resolve().parent.parent / "tokenizer" / "easyllm-tokenizer" / "tokenizer.json")

# ChatGPT quickly whipped up this webpage, may be buggy but it works pretty good for testing and visualizingthe tokenizer.
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EasyLLM Tokenizer Tester</title>
<style>
  :root {
    --bg: #0f1117;
    --card: #171a23;
    --border: #2a2f3d;
    --text: #e6e9f0;
    --muted: #8b93a7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    padding: 32px 24px 64px;
  }
  .wrap { max-width: 960px; margin: 0 auto; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  .sub { color: var(--muted); font-size: 13px; margin-bottom: 24px; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }
  textarea {
    width: 100%;
    min-height: 120px;
    background: #0d0f14;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
    resize: vertical;
  }
  textarea:focus { outline: none; border-color: #4a5468; }
  .controls { display: flex; gap: 8px; margin-top: 10px; }
  button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px 16px;
    font-size: 14px;
    cursor: pointer;
  }
  button:hover { background: #1d4ed8; }
  button.secondary { background: #2a2f3d; color: var(--text); }
  button.secondary:hover { background: #343b4c; }
  .stats { display: flex; flex-wrap: wrap; gap: 10px; margin: 14px 0; }
  .stat {
    background: #0d0f14;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: var(--muted);
  }
  .stat b { color: var(--text); font-size: 15px; display: block; }
  #result {
    background: #0d0f14;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 14px;
    line-height: 1.9;
    word-break: break-word;
    min-height: 60px;
  }
  .tok {
    display: inline-block;
    border-radius: 4px;
    padding: 1px 3px;
    margin: 0 1px;
    color: #fff;
    border: 1px solid rgba(255, 255, 255, 0.15);
  }
  .error { color: #f87171; }
  #tokenListBody { max-height: 320px; overflow: auto; line-height: 1.8; }
  #tokenListBody .row {
    display: inline-block;
    margin-right: 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
  }
  #tokenListBody .id { color: var(--muted); margin-left: 6px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>EasyLLM Tokenizer Tester</h1>
  <div class="sub">Type or paste text, then tokenize. Each token gets a colored block &mdash; same color = same token. Hover a token to see its raw value.</div>

  <div class="card">
    <textarea id="input" placeholder="Paste or type some text..."></textarea>
    <div class="controls">
      <button id="tokenize">Tokenize</button>
      <button id="tokenListToggle" class="secondary">Show token list</button>
      <button id="copy" class="secondary">Copy tokens</button>
    </div>
  </div>

  <div class="stats" id="stats"></div>
  <div id="result">Tokens will appear here.</div>
  <div id="tokenList" hidden>
    <div class="card"><div id="tokenListBody"></div></div>
  </div>
</div>

<script>
const input = document.getElementById("input");
const tokenizeBtn = document.getElementById("tokenize");
const result = document.getElementById("result");
const statsEl = document.getElementById("stats");
const tokenList = document.getElementById("tokenList");
const tokenListBody = document.getElementById("tokenListBody");
const copyBtn = document.getElementById("copy");
const listToggle = document.getElementById("tokenListToggle");

let lastTokens = [];

// Backslash-u prefix, built without literal backslashes in this source.
const U = String.fromCharCode(92) + "u";

// Deterministic hue per unique token: same token -> same color.
function hueFor(token) {
  let h = 0;
  for (let i = 0; i < token.length; i++) h = (h * 31 + token.charCodeAt(i)) >>> 0;
  return h % 360;
}

// Show escapes for non-printable characters so they are visible.
function displayToken(token) {
  let out = "";
  for (let i = 0; i < token.length; i++) {
    const code = token.charCodeAt(i);
    if (code < 32 || code === 127) {
      out += U + code.toString(16).padStart(2, "0");
    } else {
      out += token[i];
    }
  }
  return out;
}

function makeSpan(token) {
  const span = document.createElement("span");
  span.className = "tok";
  const hue = hueFor(token);
  span.style.background = "hsla(" + hue + ", 75%, 48%, 0.30)";
  span.style.borderColor = "hsla(" + hue + ", 75%, 55%, 0.5)";
  span.textContent = displayToken(token);
  span.title = JSON.stringify(token);
  return span;
}

function render(data) {
  lastTokens = data.tokens;

  // Stats
  statsEl.innerHTML = "";
  for (const [label, value] of data.stats) {
    const div = document.createElement("div");
    div.className = "stat";
    div.innerHTML = "<b>" + value + "</b>" + label;
    statsEl.appendChild(div);
  }

  // Colored token blocks
  result.innerHTML = "";
  for (const token of data.tokens) {
    result.appendChild(makeSpan(token));
  }

  // Token list (token + id)
  tokenListBody.innerHTML = "";
  data.tokens.forEach((token, i) => {
    const row = document.createElement("span");
    row.className = "row";
    row.appendChild(makeSpan(token));
    const id = document.createElement("span");
    id.className = "id";
    id.textContent = data.ids[i];
    row.appendChild(id);
    tokenListBody.appendChild(row);
  });
}

async function tokenize() {
  const text = input.value;
  if (!text) return;
  result.innerHTML = '<span class="error">Tokenizing...</span>';
  statsEl.innerHTML = "";
  try {
    const res = await fetch("/tokenize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text }),
    });
    const data = await res.json();
    if (!res.ok) {
      result.innerHTML = '<span class="error">' + data.error + "</span>";
      return;
    }
    render(data);
  } catch (e) {
    result.innerHTML = '<span class="error">Request failed: ' + e.message + "</span>";
  }
}

tokenizeBtn.addEventListener("click", tokenize);
input.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    tokenize();
  }
});
listToggle.addEventListener("click", () => {
  tokenList.hidden = !tokenList.hidden;
  listToggle.textContent = tokenList.hidden ? "Show token list" : "Hide token list";
});
copyBtn.addEventListener("click", () => {
  if (lastTokens.length) navigator.clipboard.writeText(lastTokens.join(" "));
});
</script>
</body>
</html>
"""


def load_tokenizer(path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


class Handler(BaseHTTPRequestHandler):
    tokenizer = None
    protocol_version = "HTTP/1.1"

    def _send_json(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/tokenize":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            text = json.loads(self.rfile.read(length))["text"]
        except Exception:
            self._send_json(400, {"error": "invalid JSON body"})
            return
        if Handler.tokenizer is None:
            self._send_json(503, {"error": "tokenizer not loaded. Build it first (see server output)."})
            return
        enc = Handler.tokenizer.encode(text, add_special_tokens=False)
        self._send_json(
            200,
            {
                "tokens": list(enc.tokens),
                "ids": list(enc.ids),
                "stats": [
                    ["tokens", len(enc.ids)],
                    ["unique tokens", len(set(enc.ids))],
                    ["characters", len(text)],
                    ["vocab size", Handler.tokenizer.get_vocab_size()],
                ],
            },
        )

    def log_message(self, fmt, *args):
        print(f"[tokenizer-viewer] {fmt % args}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Tokenizer test viewer (browser)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    args = parser.parse_args()

    try:
        Handler.tokenizer = load_tokenizer(args.tokenizer)
        print(f"Loaded tokenizer: {args.tokenizer} (vocab size {Handler.tokenizer.get_vocab_size():,})", flush=True)
    except Exception as e:
        Handler.tokenizer = None
        print(f"WARNING: could not load tokenizer from {args.tokenizer}: {e}", file=sys.stderr, flush=True)
        print("The page will still serve, but tokenizing will fail until the tokenizer file exists.", file=sys.stderr, flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Tokenizer viewer running at http://localhost:{args.port}", flush=True)
    print("Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
