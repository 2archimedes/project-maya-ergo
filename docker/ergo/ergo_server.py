#!/usr/bin/env python3
"""docker/ergo/ergo_server.py - an OpenAI-compatible HTTP front end for maya-ergo (Amazon Ergo on maya's mm3 engine).

Starts `maya-ergo --pack <pack> --serve ...` and speaks its line protocol (GEN / STOP / QUIT on stdin; T <id>, DONE, ERR
on stdout), one request at a time (others wait their turn).  The prompt is rendered with the pack's own chat template
(tokenizer/chat_template.jinja) and tokenized here (SentencePiece BPE over the pack's tokens.json / scores.json,
llama.cpp's algorithm; control tokens such as <ctrl0> are matched whole).  Only the standard library and jinja2.

  POST /v1/chat/completions   messages, tools, max_tokens, temperature, top_p, top_k, min_p, seed, stop, stream,
                              presence_penalty, frequency_penalty, repetition_penalty,
                              chat_template_kwargs.enable_thinking (or enable_thinking; default ERGO_THINKING),
                              suffix_draft (0 / 1: prompt lookup for this request)
  POST /v1/completions        prompt (raw text, control tokens parsed), the same sampling keys
  GET  /v1/models, /health

    ergo_server.py --pack DIR --engine /opt/maya-ergo/bin/maya-ergo [--port 8080] -- <engine flags>
"""
from __future__ import annotations

import argparse
import codecs
import collections
import heapq
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment


def log(*a):
    print("[ergo]", *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ tokenizer
class Tokenizer:
    """The pack's SentencePiece vocabulary (Gemma-3 style: no space prefix, byte fallback)."""

    def __init__(self, d: Path):
        self.tokens = json.load(open(d / "tokens.json", encoding="utf-8"))
        self.scores = json.load(open(d / "scores.json"))
        self.types = json.load(open(d / "token_type.json"))
        cfg = json.load(open(d / "tokenizer.json"))
        sid = cfg.get("special_ids", {})
        self.bos, self.eos = sid.get("bos", 2), sid.get("eos", 1)
        self.add_bos = bool(cfg.get("add_bos", False))
        self.space_prefix = bool(cfg.get("add_space_prefix", False))
        self.vocab: dict[str, int] = {}
        self.byte_id = [0] * 256
        self.special: dict[str, int] = {}
        for i, (t, ty) in enumerate(zip(self.tokens, self.types)):
            if ty == 6:                                   # <0xNN>
                self.byte_id[int(t[3:5], 16)] = i
            elif ty == 3:                                 # control: matched whole in the text
                self.special.setdefault(t, i)
            elif ty in (1, 4, 5):                         # normal, user-defined
                self.vocab.setdefault(t, i)
        self.special_re = re.compile("|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)))

    def id_of(self, s: str) -> int:
        return self.special.get(s, self.vocab.get(s, -1))

    def _spm(self, text: str, out: list[int]):
        if not text:
            return
        sym = list(text.replace(" ", "▁"))
        n = len(sym)
        nxt = list(range(1, n + 1))
        nxt[-1] = -1
        prv = list(range(-1, n - 1))
        alive = [True] * n
        heap: list = []

        def add(l, r):
            if l < 0 or r < 0:
                return
            s = sym[l] + sym[r]
            i = self.vocab.get(s)
            if i is not None:
                heapq.heappush(heap, (-self.scores[i], l, s))

        for i in range(n - 1):
            add(i, i + 1)
        while heap:
            _, l, s = heapq.heappop(heap)
            if not alive[l]:
                continue
            r = nxt[l]
            if r < 0 or sym[l] + sym[r] != s:
                continue
            sym[l] = s
            alive[r] = False
            nxt[l] = nxt[r]
            if nxt[r] >= 0:
                prv[nxt[r]] = l
            add(prv[l], l)
            add(l, nxt[l])
        i = 0
        while i >= 0:
            t = sym[i]
            tid = self.vocab.get(t)
            if tid is not None:
                out.append(tid)
            else:
                out.extend(self.byte_id[b] for b in t.encode("utf-8"))
            i = nxt[i]

    def encode(self, text: str, specials: bool = True) -> list[int]:
        out: list[int] = [self.bos] if self.add_bos else []
        if self.space_prefix:
            text = " " + text
        pos = 0
        if specials:
            for m in self.special_re.finditer(text):
                self._spm(text[pos:m.start()], out)
                out.append(self.special[m.group(0)])
                pos = m.end()
        self._spm(text[pos:], out)
        return out

    def piece(self, i: int) -> bytes:
        ty = self.types[i] if 0 <= i < len(self.types) else 3
        if ty == 6:
            return bytes([int(self.tokens[i][3:5], 16)])
        if ty == 3:
            return b""
        return self.tokens[i].replace("▁", " ").encode("utf-8")


# ------------------------------------------------------------------ chat template
def make_template(path: Path):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ engine
class Engine:
    def __init__(self, cmd: list[str]):
        log("engine:", " ".join(cmd))
        t0 = time.time()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  bufsize=1, errors="replace")
        self.lock = threading.Lock()
        self.ctx = 8192
        self.info: list[str] = []
        self.log_tail = collections.deque(maxlen=300)   # (the engine's stderr: passed on, the last lines kept)

        def tee():
            for line in self.p.stderr:
                self.log_tail.append(line.rstrip("\n"))
                sys.stderr.write(line)
                sys.stderr.flush()

        threading.Thread(target=tee, daemon=True).start()
        while True:
            line = self.p.stdout.readline()
            if not line:
                time.sleep(1)
                raise SystemExit("[ergo] the engine stopped while loading (see the lines above)")
            line = line.rstrip("\n")
            if line.startswith("READY"):
                f = line.split()
                if len(f) > 1 and f[1].isdigit():
                    self.ctx = int(f[1])
                break
            self.info.append(line)
            log(line)
        self.load_s = time.time() - t0
        log(f"engine ready in {self.load_s:.0f} s, context {self.ctx}")

    def generate(self, ids: list[int], max_new: int, keys: dict):
        """Yields ("T", id) per token, then ("DONE", fields); ("ERR", text) before a failed request's DONE."""
        with self.lock:
            kv = " ".join(f"{k}={v}" for k, v in keys.items() if v is not None)
            self.p.stdin.write(f"GEN {max_new} {kv} {','.join(map(str, ids))}\n".replace("  ", " "))
            self.p.stdin.flush()
            done = False
            try:
                while True:
                    line = self.p.stdout.readline()
                    if not line:
                        raise RuntimeError("the engine stopped")
                    if line.startswith("T "):
                        yield "T", int(line.split()[1])
                    elif line.startswith("DONE"):
                        done = True
                        yield "DONE", line.split()[1:]
                        return
                    elif line.startswith("ERR"):
                        yield "ERR", line[4:].strip()
            finally:
                if not done:                              # (the client went away, or a stop string: cancel)
                    try:
                        self.p.stdin.write("STOP\n")
                        self.p.stdin.flush()
                        while True:
                            line = self.p.stdout.readline()
                            if not line or line.startswith("DONE"):
                                break
                    except Exception:
                        pass


# ------------------------------------------------------------------ the answer's parts
class Parser:
    """Token ids -> reasoning / content / tool calls, by Ergo's markers (<ctrl1> reasoning <ctrl2> content, <ctrl3>
    tool call JSON <ctrl4>, <ctrl100> end of turn)."""

    def __init__(self, tok: Tokenizer, thinking: bool):
        self.tok = tok
        self.c2, self.c3, self.c4 = tok.id_of("<ctrl2>"), tok.id_of("<ctrl3>"), tok.id_of("<ctrl4>")
        self.mode = "reasoning" if thinking else "content"
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.calls: list[str] = []
        self.call_buf = ""

    def feed(self, i: int) -> tuple[str, str]:
        """(channel, text) of one token: channel reasoning / content / '' (markers, tool-call text kept aside)."""
        if i == self.c2 and self.mode == "reasoning":
            self.mode = "content"
            return "", ""
        if i == self.c3:
            self.mode, self.call_buf = "call", ""
            return "", ""
        if i == self.c4 and self.mode == "call":
            self.calls.append(self.call_buf + self.dec.decode(b"", final=True))
            self.mode = "content"
            return "", ""
        s = self.dec.decode(self.tok.piece(i))
        if self.mode == "call":
            self.call_buf += s
            return "", ""
        return self.mode, s

    def tool_calls(self) -> list[dict]:
        out = []
        for n, c in enumerate(self.calls):
            try:
                j = json.loads(c)
                name, args = j.get("name", ""), j.get("arguments", {})
            except Exception:
                name, args = "", c
            out.append({"index": n, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                        "function": {"name": name,
                                     "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
        return out


# ------------------------------------------------------------------ HTTP
class Server:
    def __init__(self, a, engine_cmd):
        self.a = a
        tdir = Path(a.pack) / "tokenizer"
        self.tok = Tokenizer(tdir)
        self.tpl = make_template(tdir / "chat_template.jinja")
        self.model = a.model_name
        self.engine = Engine(engine_cmd)

    def keys(self, b: dict) -> dict:
        k = {}
        for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("min_p", "min_p"),
                         ("seed", "seed"), ("presence_penalty", "penalty_present"),
                         ("frequency_penalty", "penalty_freq"), ("repetition_penalty", "penalty_repeat"),
                         ("suffix_draft", "suffix_draft")):
            v = b.get(src)
            if v is not None:
                k[dst] = int(v) if isinstance(v, bool) else v
        return k

    def run(self, ids, b, thinking, on_delta):
        """Generates; on_delta(channel, text) for each piece of the answer.  Returns (parser, done fields, error)."""
        max_new = b.get("max_completion_tokens") or b.get("max_tokens") or self.a.max_tokens
        max_new = max(1, min(int(max_new), self.engine.ctx - len(ids) - 1))
        if max_new < 1 or len(ids) >= self.engine.ctx:
            return None, None, f"the prompt ({len(ids)} tokens) does not fit the context ({self.engine.ctx})"
        stops = b.get("stop") or []
        stops = [stops] if isinstance(stops, str) else list(stops)
        hold = max((len(s) for s in stops), default=1) - 1
        p = Parser(self.tok, thinking)
        pending, done, err = "", None, None
        gen = self.engine.generate(ids, max_new, self.keys(b))
        try:
            for kind, v in gen:
                if kind == "T":
                    ch, s = p.feed(v)
                    if ch != "content" or not stops:
                        if s:
                            on_delta(ch, s)
                        continue
                    pending += s
                    hit = min((pending.find(x) for x in stops if x in pending), default=-1)
                    if hit >= 0:
                        if pending[:hit]:
                            on_delta("content", pending[:hit])
                        pending = ""
                        done = ["?", str(len(ids)), "0", "0", "stop"]
                        break
                    if len(pending) > hold:
                        on_delta("content", pending[:len(pending) - hold])
                        pending = pending[len(pending) - hold:]
                elif kind == "ERR":
                    err = v
                elif kind == "DONE":
                    done = v
        finally:
            gen.close()
        if pending:
            on_delta("content", pending)
        return p, done, err

    @staticmethod
    def finish_reason(done, parser) -> str:
        if parser is not None and parser.calls:
            return "tool_calls"
        r = done[4] if done and len(done) > 4 else "stop"
        return "length" if r in ("length", "max", "max_new", "limit") else "stop"

    @staticmethod
    def usage(ids, done, n_out):
        u = {"prompt_tokens": len(ids), "completion_tokens": n_out, "total_tokens": len(ids) + n_out}
        if done and len(done) >= 4:
            try:
                pre, dec = float(done[2]), float(done[3])
                u["timings"] = {"prefill_ms": pre, "decode_ms": dec,
                                "tokens_per_second": round(n_out / (dec / 1000.0), 2) if dec > 0 else None}
                if len(done) >= 7:
                    u["timings"].update({"lookup_kept": int(done[5]), "lookup_drafted": int(done[6])})
            except ValueError:
                pass
        return u


def make_handler(S: Server):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            log(self.address_string(), fmt % args)

        def _json(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _auth(self) -> bool:
            if not S.a.api_key:
                return True
            if self.headers.get("Authorization", "") == "Bearer " + S.a.api_key:
                return True
            self._json(401, {"error": {"message": "invalid API key", "type": "auth"}})
            return False

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                return self._json(200, {"status": "ok", "model": S.model, "context": S.engine.ctx})
            if not self._auth():
                return
            if self.path.rstrip("/") == "/ergo/info":
                return self._json(200, {"engine_info": S.engine.info, "load_s": S.engine.load_s,
                                        "context": S.engine.ctx, "log_tail": list(S.engine.log_tail),
                                        "image": os.environ.get("ERGO_IMAGE_VERSION", "?")})
            if self.path.rstrip("/") == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": S.model, "object": "model",
                                                                    "owned_by": "maya-ergo",
                                                                    "context_length": S.engine.ctx}]})
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self._auth():
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                b = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
            path = self.path.rstrip("/")
            try:
                if path == "/v1/chat/completions":
                    kw = b.get("chat_template_kwargs") or {}
                    thinking = kw.get("enable_thinking", b.get("enable_thinking", S.a.thinking))
                    if b.get("reasoning_effort") is not None:
                        thinking = b["reasoning_effort"] not in ("none", "minimal", None)
                    text = S.tpl.render(messages=b.get("messages", []), tools=b.get("tools") or None,
                                        add_generation_prompt=True, enable_thinking=bool(thinking))
                    ids = S.tok.encode(text)
                    return self._complete(b, ids, bool(thinking), chat=True)
                if path == "/v1/completions":
                    prompt = b.get("prompt", "")
                    prompt = prompt[0] if isinstance(prompt, list) else prompt
                    return self._complete(b, S.tok.encode(prompt), False, chat=False)
            except jinja2.exceptions.TemplateError as e:
                return self._json(400, {"error": {"message": f"chat template: {e}"}})
            self._json(404, {"error": {"message": "not found"}})

        def _complete(self, b, ids, thinking, chat):
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            obj = "chat.completion" if chat else "text_completion"
            n_out = [0]
            if not b.get("stream"):
                parts = {"content": [], "reasoning": []}

                def keep(ch, s):
                    n_out[0] += 1
                    parts[ch].append(s)

                p, done, err = S.run(ids, b, thinking, keep)
                if err and not "".join(parts["content"]):
                    return self._json(500, {"error": {"message": err}})
                n_out[0] = int(done[0]) if done and done[0].isdigit() else n_out[0]
                content = "".join(parts["content"])
                if chat:
                    msg = {"role": "assistant", "content": content}
                    if parts["reasoning"]:
                        msg["reasoning_content"] = "".join(parts["reasoning"])
                    if p is not None and p.calls:
                        msg["tool_calls"] = p.tool_calls()
                    choice = {"index": 0, "message": msg, "finish_reason": S.finish_reason(done, p)}
                else:
                    choice = {"index": 0, "text": content, "finish_reason": S.finish_reason(done, p)}
                return self._json(200, {"id": rid, "object": obj, "created": created, "model": S.model,
                                        "choices": [choice], "usage": S.usage(ids, done, n_out[0])})
            # streamed: server-sent events
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            cobj = "chat.completion.chunk" if chat else "text_completion"

            def send(payload):
                self.wfile.write(b"data: " + json.dumps(payload, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()

            def chunk(delta=None, finish=None, **extra):
                c = {"index": 0, "finish_reason": finish}
                if chat:
                    c["delta"] = delta or {}
                else:
                    c["text"] = (delta or {}).get("content", "")
                d = {"id": rid, "object": cobj, "created": created, "model": S.model, "choices": [c]}
                d.update(extra)
                send(d)

            if chat:
                chunk({"role": "assistant", "content": ""})

            def on(ch, s):
                n_out[0] += 1
                chunk({"reasoning_content": s} if ch == "reasoning" else {"content": s})

            try:
                p, done, err = S.run(ids, b, thinking, on)
                if err:
                    send({"error": {"message": err}})
                if chat and p is not None and p.calls:
                    chunk({"tool_calls": p.tool_calls()})
                n = int(done[0]) if done and done[0].isdigit() else n_out[0]
                chunk(None, S.finish_reason(done, p), usage=S.usage(ids, done, n))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                log("client went away; generation stopped")

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--engine", default="/opt/maya-ergo/bin/maya-ergo")
    ap.add_argument("--host", default=os.environ.get("ERGO_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("ERGO_PORT", "8080")))
    ap.add_argument("--model-name", default=os.environ.get("ERGO_MODEL_NAME", "ergo"))
    ap.add_argument("--api-key", default=os.environ.get("ERGO_API_KEY", ""))
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("ERGO_MAX_TOKENS", "4096")))
    ap.add_argument("--thinking", type=int, default=int(os.environ.get("ERGO_THINKING", "0")))
    ap.add_argument("--tokenize", metavar="TEXT_FILE", help="print the token ids of a file and exit (a check)")
    ap.add_argument("engine_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.tokenize:
        tok = Tokenizer(Path(a.pack) / "tokenizer")
        print(",".join(map(str, tok.encode(Path(a.tokenize).read_text(encoding="utf-8")))))
        return
    extra = [x for x in a.engine_args if x != "--"]
    S = Server(a, [a.engine, "--pack", a.pack, "--serve"] + extra)
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(S))
    log(f"OpenAI-compatible API on http://{a.host}:{a.port}/v1 (model '{a.model_name}')")
    def on_term(*_):                                     # (docker stop: quit the engine cleanly)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            S.engine.p.stdin.write("QUIT\n")
            S.engine.p.stdin.flush()
            S.engine.p.wait(timeout=30)
        except Exception:
            S.engine.p.kill()


if __name__ == "__main__":
    main()
