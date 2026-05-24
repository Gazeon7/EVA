"""EVA voice flow automated tests.

Usage: python tests/test_voice_flow.py --base http://127.0.0.1:8000
Requires: pip install websockets
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.request

PASS = "[PASS]"
FAIL = "[FAIL]"


def api(base, path):
    with urllib.request.urlopen(f"{base}{path}") as r:
        return json.loads(r.read())


async def recv_text_msg(ws, timeout=10):
    """Receive next text (JSON) message, skip binary (TTS audio)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.5, deadline - time.time()))
            if isinstance(raw, str):
                return json.loads(raw)
            # binary = TTS audio, skip
        except asyncio.TimeoutError:
            return None
    return None


async def wait_for_msg_type(ws, msg_type, timeout=15):
    """Wait for a specific message type, return it or None."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = await recv_text_msg(ws, timeout=max(0.5, deadline - time.time()))
        if msg is None:
            return None
        if msg.get("type") == msg_type:
            return msg
    return None


async def drain_until_done(ws, timeout=30):
    """Collect all messages until done or timeout. Returns (chunks, done_msg)."""
    chunks = []
    done_msg = None
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = await recv_text_msg(ws, timeout=max(0.5, deadline - time.time()))
        if msg is None:
            break
        if msg.get("type") == "chunk":
            chunks.append(msg["data"]["text"])
        elif msg.get("type") == "done":
            done_msg = msg
            break
    return chunks, done_msg


class TestCase:
    def __init__(self, name):
        self.name = name
        self.errors = []

    def check(self, condition, msg):
        if condition:
            print(f"  {PASS} {msg}")
        else:
            print(f"  {FAIL} {msg}")
            self.errors.append(msg)

    def ok(self):
        return len(self.errors) == 0


def test_health(base):
    t = TestCase("Service health")
    try:
        data = api(base, "/admin/eva-core")
        t.check("state" in data, "eva-core endpoint accessible")
        t.check(data["state"] in ("idle", "listening"), f"initial state ok: {data['state']}")
        t.check(data["generation"] == 0, f"generation is 0: {data['generation']}")
        t.check(data["active_turn"] is None, "no active turn")
    except Exception as e:
        t.check(False, f"cannot connect: {e}")
    return t


def test_debug_endpoints(base):
    t = TestCase("Debug endpoints")
    try:
        events = api(base, "/admin/eva-core/events?n=5")
        t.check(isinstance(events, list), f"events returns list, len={len(events)}")
        logs = api(base, "/admin/logs?n=5")
        t.check(isinstance(logs, list), f"logs returns list, len={len(logs)}")
        snap = api(base, "/admin/eva-core")
        for k in ("state", "generation", "stt_generation", "output_active", "has_active_turn"):
            t.check(k in snap, f"snapshot has {k}")
    except Exception as e:
        t.check(False, f"request failed: {e}")
    return t


async def test_ws_handshake(base):
    t = TestCase("WebSocket handshake")
    try:
        import websockets
    except ImportError:
        t.check(False, "pip install websockets")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with websockets.connect(ws_url) as ws:
            msg = await recv_text_msg(ws, timeout=5)
            t.check(msg is not None, "received message")
            t.check(msg.get("type") == "hello", "received hello")
            t.check("version" in msg.get("data", {}), "has version")
            t.check("features" in msg.get("data", {}), "has features")
            feats = msg["data"]["features"]
            t.check("stt" in feats, f"features has stt: {feats}")
            t.check("tts" in feats, f"features has tts: {feats}")
    except Exception as e:
        t.check(False, f"WS failed: {e}")
    return t


async def test_text_chat(base):
    t = TestCase("Text chat flow")
    try:
        import websockets
    except ImportError:
        t.check(False, "pip install websockets")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with websockets.connect(ws_url) as ws:
            await recv_text_msg(ws, timeout=5)  # hello
            await ws.send(json.dumps({"type": "chat", "data": {"text": "hello"}}))

            chunks, done_msg = await drain_until_done(ws, timeout=30)
            t.check(len(chunks) > 0, f"got {len(chunks)} chunks")
            t.check(done_msg is not None, "got done signal")

            # Wait for TTS to finish
            await asyncio.sleep(3)

            state = api(base, "/admin/eva-core")
            t.check(state["state"] in ("idle", "listening"), f"state recovered: {state['state']}")
            t.check(state["active_turn"] is None, "active_turn cleared")
    except Exception as e:
        t.check(False, f"failed: {e}")
    return t


async def test_text_interrupt(base):
    t = TestCase("Text interrupt")
    try:
        import websockets
    except ImportError:
        t.check(False, "pip install websockets")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with websockets.connect(ws_url) as ws:
            await recv_text_msg(ws, timeout=5)  # hello

            # Start a chat
            await ws.send(json.dumps({"type": "chat", "data": {"text": "hello"}}))

            # Wait for first chunk
            got_chunk = False
            deadline = time.time() + 10
            while time.time() < deadline:
                msg = await recv_text_msg(ws, timeout=max(0.5, deadline - time.time()))
                if msg is None:
                    break
                if msg.get("type") == "chunk":
                    got_chunk = True
                    break
                if msg.get("type") == "done":
                    break

            t.check(got_chunk, "got first chunk")

            if got_chunk:
                # Interrupt
                await ws.send(json.dumps({"type": "interrupt"}))
                msg = await wait_for_msg_type(ws, "interrupted", timeout=5)
                t.check(msg is not None, "got interrupted message")

                state = api(base, "/admin/eva-core")
                t.check(state["generation"] >= 1, f"generation bumped: {state['generation']}")
    except Exception as e:
        t.check(False, f"failed: {e}")
    return t


async def test_multi_turn(base):
    t = TestCase("Multi-turn chat")
    try:
        import websockets
    except ImportError:
        t.check(False, "pip install websockets")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with websockets.connect(ws_url) as ws:
            await recv_text_msg(ws, timeout=5)  # hello

            for i in range(3):
                await ws.send(json.dumps({"type": "chat", "data": {"text": f"say {i+1}"}}))
                _, done_msg = await drain_until_done(ws, timeout=20)
                t.check(done_msg is not None, f"turn {i+1} got done")
                await asyncio.sleep(2)  # let TTS finish

            state = api(base, "/admin/eva-core")
            t.check(state["state"] in ("idle", "listening"), f"state ok: {state['state']}")
            t.check(state["active_turn"] is None, "active_turn cleared")
    except Exception as e:
        t.check(False, f"failed: {e}")
    return t


async def test_interrupt_then_continue(base):
    t = TestCase("Interrupt then new chat")
    try:
        import websockets
    except ImportError:
        t.check(False, "pip install websockets")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with websockets.connect(ws_url) as ws:
            await recv_text_msg(ws, timeout=5)  # hello

            # Round 1: long request
            await ws.send(json.dumps({"type": "chat", "data": {"text": "count to 100"}}))
            await asyncio.sleep(1)

            # Interrupt
            await ws.send(json.dumps({"type": "interrupt"}))
            msg = await wait_for_msg_type(ws, "interrupted", timeout=5)

            # Drain any remaining messages from round 1
            deadline = time.time() + 2
            while time.time() < deadline:
                m = await recv_text_msg(ws, timeout=0.5)
                if m is None:
                    break

            # Round 2: normal chat after interrupt
            await ws.send(json.dumps({"type": "chat", "data": {"text": "hello"}}))
            _, done_msg = await drain_until_done(ws, timeout=20)
            t.check(done_msg is not None, "chat works after interrupt")

            await asyncio.sleep(2)

            state = api(base, "/admin/eva-core")
            t.check(state["state"] in ("idle", "listening"), f"state ok: {state['state']}")
            t.check(state["active_turn"] is None, "active_turn cleared")
    except Exception as e:
        t.check(False, f"failed: {e}")
    return t


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base.rstrip("/")

    print(f"\nEVA Voice Flow Tests -- {base}\n{'='*50}")

    results = []
    results.append(test_health(base))
    results.append(test_debug_endpoints(base))
    results.append(await test_ws_handshake(base))
    results.append(await test_text_chat(base))
    results.append(await test_text_interrupt(base))
    results.append(await test_multi_turn(base))
    results.append(await test_interrupt_then_continue(base))

    print(f"\n{'='*50}")
    total = len(results)
    passed = sum(1 for r in results if r.ok())
    print(f"Total: {total}, Passed: {passed}, Failed: {total - passed}")

    if any(not r.ok() for r in results):
        for r in results:
            if not r.ok():
                for e in r.errors:
                    print(f"  {FAIL} [{r.name}] {e}")
        sys.exit(1)
    else:
        print("All passed")


if __name__ == "__main__":
    asyncio.run(main())
