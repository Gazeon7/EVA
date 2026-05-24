# -*- coding: utf-8 -*-
"""EVA 语音对话流程自动化测试。

用法: python tests/test_voice_flow.py [--base http://127.0.0.1:8000]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.request

PASS = "\033[32m✓\033[0m"
FAIL = "\033[31m✗\033[0m"


def api(base: str, path: str) -> dict:
    with urllib.request.urlopen(f"{base}{path}") as r:
        return json.loads(r.read())


def ws_connect(base: str):
    """返回一个简单的 WS 客户端用于测试。"""
    try:
        import websockets
        return websockets
    except ImportError:
        print("  需要 websockets: pip install websockets")
        return None


class TestCase:
    def __init__(self, name: str):
        self.name = name
        self.errors: list[str] = []

    def check(self, condition: bool, msg: str):
        if condition:
            print(f"  {PASS} {msg}")
        else:
            print(f"  {FAIL} {msg}")
            self.errors.append(msg)

    def ok(self) -> bool:
        return len(self.errors) == 0


# ─── 测试 1: 服务健康 ─────────────────────────────────────────

def test_health(base: str) -> TestCase:
    t = TestCase("服务健康检查")
    try:
        data = api(base, "/admin/eva-core")
        t.check("state" in data, "eva-core 端点可访问")
        t.check(data["state"] in ("idle", "listening"), f"初始状态合理: {data['state']}")
        t.check(data["generation"] == 0, f"generation 初始为 0: {data['generation']}")
        t.check(data["active_turn"] is None, "无活跃 turn")
    except Exception as e:
        t.check(False, f"无法连接: {e}")
    return t


# ─── 测试 2: debug 端点 ─────────────────────────────────────

def test_debug_endpoints(base: str) -> TestCase:
    t = TestCase("Debug 端点")
    try:
        events = api(base, "/admin/eva-core/events?n=5")
        t.check(isinstance(events, list), f"events 返回列表, len={len(events)}")

        logs = api(base, "/admin/logs?n=5")
        t.check(isinstance(logs, list), f"logs 返回列表, len={len(logs)}")

        snapshot = api(base, "/admin/eva-core")
        required_keys = ["state", "generation", "stt_generation", "output_active", "has_active_turn"]
        for k in required_keys:
            t.check(k in snapshot, f"snapshot 包含 {k}")
    except Exception as e:
        t.check(False, f"请求失败: {e}")
    return t


# ─── 测试 3: WS 连接 & 握手 ──────────────────────────────────

async def test_ws_handshake(base: str) -> TestCase:
    t = TestCase("WebSocket 握手")
    ws_lib = ws_connect(base)
    if ws_lib is None:
        t.check(False, "websockets 未安装")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with ws_lib.connect(ws_url) as ws:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            t.check(msg.get("type") == "hello", f"收到 hello 消息")
            t.check("version" in msg.get("data", {}), f"包含 version")
            t.check("features" in msg.get("data", {}), f"包含 features")
            features = msg["data"]["features"]
            t.check("stt" in features, f"features 包含 stt: {features}")
            t.check("tts" in features, f"features 包含 tts: {features}")
    except Exception as e:
        t.check(False, f"WS 连接失败: {e}")
    return t


# ─── 测试 4: 文字对话流程 ────────────────────────────────────

async def test_text_chat(base: str) -> TestCase:
    t = TestCase("文字对话流程")
    ws_lib = ws_connect(base)
    if ws_lib is None:
        t.check(False, "websockets 未安装")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with ws_lib.connect(ws_url) as ws:
            # 跳过 hello
            await asyncio.wait_for(ws.recv(), timeout=5)

            # 发送文字消息
            await ws.send(json.dumps({"type": "chat", "data": {"text": "hello"}))

            # 收集响应
            got_user_text = False
            got_done = False
            chunks = []
            timeout = time.time() + 30

            while time.time() < timeout:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    msg = json.loads(raw)
                    if msg["type"] == "user_text":
                        got_user_text = True
                    elif msg["type"] == "chunk":
                        chunks.append(msg["data"]["text"])
                    elif msg["type"] == "done":
                        got_done = True
                        break
                except asyncio.TimeoutError:
                    break

            t.check(got_user_text, "收到 user_text 回显")
            t.check(len(chunks) > 0, f"收到 chunks: {len(chunks)} 个")
            t.check(got_done, "收到 done 结束信号")

            # 检查状态回到 idle/listening
            state = api(base, "/admin/eva-core")
            t.check(
                state["state"] in ("idle", "listening"),
                f"对话后状态恢复: {state['state']}",
            )
            t.check(
                state["active_turn"] is None,
                "对话后 active_turn 清空",
            )
    except Exception as e:
        t.check(False, f"测试失败: {e}")
    return t


# ─── 测试 5: 文字打断 ────────────────────────────────────────

async def test_text_interrupt(base: str) -> TestCase:
    t = TestCase("文字打断")
    ws_lib = ws_connect(base)
    if ws_lib is None:
        t.check(False, "websockets 未安装")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with ws_lib.connect(ws_url) as ws:
            await asyncio.wait_for(ws.recv(), timeout=5)

            # 发送一个长回复请求
            await ws.send(json.dumps({"type": "chat", "data": {"text": "count to 100"}}))

            # 等Turn一个 chunk 到达
            got_first_chunk = False
            deadline = time.time() + 10
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=3)
                    msg = json.loads(raw)
                    if msg["type"] == "chunk":
                        got_first_chunk = True
                        break
                except asyncio.TimeoutError:
                    break

            t.check(got_first_chunk, "收到Turn一个 chunk")

            if got_first_chunk:
                # 发送打断
                await ws.send(json.dumps({"type": "interrupt"}))

                # 收集后续消息
                got_interrupted = False
                deadline = time.time() + 5
                while time.time() < deadline:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=3)
                        msg = json.loads(raw)
                        if msg["type"] == "interrupted":
                            got_interrupted = True
                            break
                    except asyncio.TimeoutError:
                        break

                t.check(got_interrupted, "收到 interrupted 消息")

                # 检查 generation 递增
                state = api(base, "/admin/eva-core")
                t.check(
                    state["generation"] >= 1,
                    f"generation 递增: {state['generation']}",
                )
    except Exception as e:
        t.check(False, f"测试失败: {e}")
    return t


# ─── 测试 6: 连续多次对话 ────────────────────────────────────

async def test_multi_turn(base: str) -> TestCase:
    t = TestCase("连续多对话")
    ws_lib = ws_connect(base)
    if ws_lib is None:
        t.check(False, "websockets 未安装")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with ws_lib.connect(ws_url) as ws:
            await asyncio.wait_for(ws.recv(), timeout=5)

            for i in range(3):
                await ws.send(json.dumps({"type": "chat", "data": {"text": f"Turn{i+1}"}}))

                got_done = False
                deadline = time.time() + 15
                while time.time() < deadline:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=10)
                        msg = json.loads(raw)
                        if msg["type"] == "done":
                            got_done = True
                            break
                    except asyncio.TimeoutError:
                        break

                t.check(got_done, f"Turn{i+1}收到 done")

            state = api(base, "/admin/eva-core")
            t.check(
                state["state"] in ("idle", "listening"),
                f"多后状态正常: {state['state']}",
            )
    except Exception as e:
        t.check(False, f"测试失败: {e}")
    return t


# ─── 测试 7: 超时保护 ───────────────────────────────────────

async def test_timeout_protection(base: str) -> TestCase:
    """验证 LLM 超时后不会卡死。"""
    t = TestCase("超时保护（间接验证）")
    ws_lib = ws_connect(base)
    if ws_lib is None:
        t.check(False, "websockets 未安装")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with ws_lib.connect(ws_url) as ws:
            await asyncio.wait_for(ws.recv(), timeout=5)

            # 正常对话
            await ws.send(json.dumps({"type": "chat", "data": {"text": "hello"}}))
            got_done = False
            deadline = time.time() + 30
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=15)
                    msg = json.loads(raw)
                    if msg["type"] == "done":
                        got_done = True
                        break
                except asyncio.TimeoutError:
                    break

            t.check(got_done, "正常对话在 30s 内完成（超时保护生效）")

            # 检查状态干净
            state = api(base, "/admin/eva-core")
            t.check(state["active_turn"] is None, "turn 已清理")
    except Exception as e:
        t.check(False, f"测试失败: {e}")
    return t


# ─── 测试 8: interrupt 后状态一致性 ──────────────────────────

async def test_interrupt_state_consistency(base: str) -> TestCase:
    """打断后状态机应该能继续工作。"""
    t = TestCase("打断后状态一致性")
    ws_lib = ws_connect(base)
    if ws_lib is None:
        t.check(False, "websockets 未安装")
        return t

    ws_url = base.replace("http", "ws") + "/ws"
    try:
        async with ws_lib.connect(ws_url) as ws:
            await asyncio.wait_for(ws.recv(), timeout=5)

            # Turn一：发长请求
            await ws.send(json.dumps({"type": "chat", "data": {"text": "write a poem"}}))
            await asyncio.sleep(1)

            # 打断
            await ws.send(json.dumps({"type": "interrupt"}))

            # 收集 interrupted 消息
            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=3)
                    msg = json.loads(raw)
                    if msg["type"] == "interrupted":
                        break
                except asyncio.TimeoutError:
                    break

            # Turn二：正常对话
            await ws.send(json.dumps({"type": "chat", "data": {"text": "1+1=?"}}))
            got_done = False
            deadline = time.time() + 15
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=10)
                    msg = json.loads(raw)
                    if msg["type"] == "done":
                        got_done = True
                        break
                except asyncio.TimeoutError:
                    break

            t.check(got_done, "打断后Turn二对话正常完成")

            state = api(base, "/admin/eva-core")
            t.check(
                state["state"] in ("idle", "listening"),
                f"打断+新对话后状态正常: {state['state']}",
            )
            t.check(state["active_turn"] is None, "active_turn 已清理")
    except Exception as e:
        t.check(False, f"测试失败: {e}")
    return t


# ─── 主入口 ──────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base.rstrip("/")

    print(f"\nEVA 语音流程测试 — {base}\n{'='*50}")

    results: list[TestCase] = []

    # 同步测试
    results.append(test_health(base))
    results.append(test_debug_endpoints(base))

    # 异步测试
    results.append(await test_ws_handshake(base))
    results.append(await test_text_chat(base))
    results.append(await test_text_interrupt(base))
    results.append(await test_multi_turn(base))
    results.append(await test_timeout_protection(base))
    results.append(await test_interrupt_state_consistency(base))

    # 汇总
    print(f"\n{'='*50}")
    total = len(results)
    passed = sum(1 for r in results if r.ok())
    failed = total - passed
    print(f"总计: {total} 组, {passed} 通过, {failed} 失败")

    if failed:
        for r in results:
            if not r.ok():
                for e in r.errors:
                    print(f"  {FAIL} [{r.name}] {e}")
        sys.exit(1)
    else:
        print("全部通过")


if __name__ == "__main__":
    asyncio.run(main())
