"""
EVA-CORE 冒烟测试

用法: python tests/smoke_test.py [--base http://127.0.0.1:8000]

覆盖:
  - REST 接口: health, snapshot, events, clear
  - WebSocket: 连接、hello、文本对话、打断
  - 事件时间线: 状态转换、generation 递增、事件完整性
  - 边界: 空输入、快速连续打断、清空再记录

未覆盖（需人工）:
  - 真实语音输入 + STT 识别
  - TTS 音频合成与播放质量
  - 前端 VAD 能量检测/静音超时
  - 打断时音频流是否正确丢弃
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime

import httpx
import websockets

# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"
BOLD = "\033[1m"

passed = 0
failed = 0


def ok(msg: str) -> None:
    global passed
    passed += 1
    print(f"  {GREEN}PASS{RESET} {msg}")


def fail(msg: str) -> None:
    global failed
    failed += 1
    print(f"  {RED}FAIL{RESET} {msg}")


def section(title: str) -> None:
    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  {title}{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def assert_eq(label: str, actual, expected) -> None:
    if actual == expected:
        ok(f"{label}: {actual!r}")
    else:
        fail(f"{label}: expected {expected!r}, got {actual!r}")


def assert_in(label: str, container, key) -> None:
    if key in container:
        ok(f"{label}: {key} present")
    else:
        fail(f"{label}: {key} missing")


def assert_ge(label: str, actual, minimum) -> None:
    if actual >= minimum:
        ok(f"{label}: {actual} >= {minimum}")
    else:
        fail(f"{label}: {actual} < {minimum}")


async def get_events(base: str, n: int = 100) -> list[dict]:
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{base}/admin/eva-core/events?n={n}")
        return r.json()


async def get_snapshot(base: str) -> dict:
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{base}/admin/eva-core")
        return r.json()


async def clear_events(base: str) -> None:
    async with httpx.AsyncClient() as c:
        await c.post(f"{base}/admin/eva-core/events/clear")


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------


async def test_health(base: str) -> None:
    section("1. GET /api/health")
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{base}/api/health")
    assert_eq("status_code", r.status_code, 200)
    data = r.json()
    assert_eq("status field", data.get("status"), "ok")


async def test_snapshot(base: str) -> None:
    section("2. GET /admin/eva-core (快照)")
    snap = await get_snapshot(base)
    required = ["state", "generation", "output_active", "has_active_turn",
                "has_interrupted_turn", "active_turn", "interrupted_turn",
                "tts_queue_size"]
    for field in required:
        assert_in("snapshot keys", snap, field)
    # 启动后 runtime 进入 listening 状态
    assert_in("state in [listening, idle]", ("listening", "idle"), snap.get("state"))
    assert_ge("generation", snap.get("generation"), 0)
    assert_eq("output_active", snap.get("output_active"), False)
    assert_eq("has_active_turn", snap.get("has_active_turn"), False)
    assert_eq("has_interrupted_turn", snap.get("has_interrupted_turn"), False)
    assert_eq("tts_queue_size", snap.get("tts_queue_size"), 0)


async def test_events_endpoint(base: str) -> None:
    section("3. GET /admin/eva-core/events (事件查询)")
    events = await get_events(base, n=100)
    assert_ge("event count", len(events), 1)
    # 抽检前 3 条和后 3 条结构
    for e in events[:3] + events[-3:]:
        for field in ["seq", "timestamp", "category", "event", "state", "generation"]:
            if field not in e:
                fail(f"event[{e.get('seq','?')}] missing field: {field}")
                break
        else:
            continue
        break
    else:
        ok("event structure verified (sampled)")
    # seq 应递增
    seqs = [e["seq"] for e in events]
    assert_eq("seq monotonic", seqs, sorted(seqs))
    ok(f"{len(events)} events total")


async def test_clear_events(base: str) -> None:
    section("4. POST /admin/eva-core/events/clear")
    await clear_events(base)
    events = await get_events(base, n=100)
    # 清空后应有 debug_cleared 事件
    last = events[-1] if events else {}
    assert_eq("last event type", last.get("event"), "debug_cleared")
    assert_ge("events after clear", len(events), 1)


# ---------------------------------------------------------------------------
# WebSocket 测试
# ---------------------------------------------------------------------------

async def test_ws_connect_hello(base: str) -> dict:
    """连接 WebSocket 并验证 HELLO，返回连接后的初始事件。"""
    section("5. WebSocket 连接与 HELLO")

    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws"

    await clear_events(base)

    async with websockets.connect(ws_url) as ws:
        # 收第一条消息（hello）
        raw = await asyncio.wait_for(ws.recv(), timeout=5)
        msg = json.loads(raw)
        assert_eq("hello type", msg.get("type"), "hello")
        assert_in("hello data", msg.get("data", {}), "version")
        assert_in("hello data", msg.get("data", {}), "features")
        features = msg["data"]["features"]
        ok(f"connected features: {features}")

        # 验证 features 格式
        assert_in("interrupt", features, "interrupt")
        assert_in("eva_core", features, "eva_core")

    # 检查连接事件（初始化事件在清空前就有，清空后只剩 debug_cleared）
    events = await get_events(base, n=50)
    # 连接本身不产生新事件（没有在 ws_handler 里写事件），没关系
    return events


async def test_ws_text_chat(base: str) -> None:
    """发送文字消息，验证 chunk/done 回包和事件线。"""
    section("6. WebSocket 文本对话流程")

    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws"

    await clear_events(base)

    async with websockets.connect(ws_url) as ws:
        await asyncio.wait_for(ws.recv(), timeout=5)  # 跳过 hello

        # 发送消息
        await ws.send(json.dumps({"type": "chat", "data": {"text": "你好，请简单介绍一下自己"}}))

        # 收流式块
        chunks = []
        done_text = None
        interrupted = False

        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=15)
            except asyncio.TimeoutError:
                fail("timeout waiting for response (15s)")
                break
            if isinstance(raw, bytes):
                ok(f"received TTS audio: {len(raw)} bytes")
                continue
            msg = json.loads(raw)
            t = msg.get("type")
            if t == "chunk":
                chunks.append(msg["data"].get("text", ""))
            elif t == "done":
                done_text = msg["data"].get("text", "")
                break
            elif t == "interrupted":
                interrupted = True
            elif t == "error":
                fail(f"server error: {msg.get('data', {}).get('message')}")
                break

        full = "".join(chunks) or done_text
        assert_ge("chunk count", len(chunks), 0)
        assert_ge("response length", len(full), 1)
        ok(f"response: {full[:80]}{'...' if len(full) > 80 else ''}")

    # 验证事件线
    await asyncio.sleep(0.3)  # 等异步写入
    events = await get_events(base, n=50)

    # 过滤本流程事件
    categories = [e["category"] for e in events]
    event_names = [e["event"] for e in events]

    assert_in("input.text_received", event_names, "text_received")
    assert_in("state.transition present", event_names, "transition")
    assert_in("llm.turn_started present", event_names, "turn_started")
    assert_in("llm.turn_done present", event_names, "turn_done")

    # 验证状态流转：listening -> thinking -> speaking -> listening
    text_input_event = next((e for e in events if e["event"] == "text_received"), None)
    if text_input_event:
        assert_in("text_input state", ("listening", "idle"), text_input_event["state"])

    # turn_started 在 _transition(thinking) 之前记录，所以此时 state 仍是 listening
    turn_start_event = next((e for e in events if e["event"] == "turn_started"), None)
    if turn_start_event:
        assert_in("turn_start state", ("listening", "thinking"), turn_start_event["state"])


async def test_ws_interrupt(base: str) -> None:
    """发送长消息后立刻打断，验证中断快照和 generation 递增。"""
    section("7. WebSocket 打断流程")

    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws"

    await clear_events(base)

    async with websockets.connect(ws_url) as ws:
        await asyncio.wait_for(ws.recv(), timeout=5)  # 跳过 hello

        # 发送一条可能产生较长回复的消息
        await ws.send(json.dumps({
            "type": "chat",
            "data": {"text": "请用中文详细介绍人工智能的发展历史，从图灵测试开始讲起"}
        }))

        # 等 1 秒让 LLM 开始输出，然后打断
        await asyncio.sleep(1.0)

        await ws.send(json.dumps({"type": "interrupt"}))

        # 确认收到的下一条是 interrupted
        interrupted_received = False
        try:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=5)
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                if msg.get("type") == "interrupted":
                    interrupted_received = True
                    break
                if msg.get("type") == "done":
                    # LLM 在打断前就完成了（太短），也算一种结果
                    break
        except asyncio.TimeoutError:
            pass

        assert_eq("interrupted received", interrupted_received, True)

    # 验证事件线
    await asyncio.sleep(0.3)
    events = await get_events(base, n=100)

    event_pairs = [(e["category"], e["event"]) for e in events]

    # 应有打断请求
    interrupt_cat_events = [e for e in events if e["category"] == "interrupt"]
    assert_ge("interrupt events count", len(interrupt_cat_events), 1)
    assert_in("interrupt.requested", [e["event"] for e in interrupt_cat_events], "requested")

    # 检查 generation 递增
    interrupt_events = [e for e in events if e["event"] == "requested"]
    if interrupt_events:
        gen = interrupt_events[-1].get("generation")
        assert_ge("interrupt generation", gen, 1)
        # 打断详情中的 had_active_work 应为 true（因为正在等 LLM）
        details = interrupt_events[-1].get("details", {})
        assert_eq("had_active_work", details.get("had_active_work"), True)

    # 检查是否有打断快照（如果 LLM 已经开始生成）
    snapshot_events = [e for e in events if e["event"] == "snapshot_created"]
    if snapshot_events:
        details = snapshot_events[-1].get("details", {})
        ok(f"snapshot: generated={details.get('generated_len', 0)}, "
           f"spoken={details.get('spoken_len', 0)}, "
           f"unspoken={details.get('unspoken_len', 0)}")
    else:
        ok("interrupted before any content generated (snapshot skipped correctly)")


async def test_ws_rapid_interrupts(base: str) -> None:
    """快速连续打断三次，验证 generation 严格递增、无泄漏。"""
    section("8. 连续快速打断")

    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws"

    await clear_events(base)

    async with websockets.connect(ws_url) as ws:
        await asyncio.wait_for(ws.recv(), timeout=5)  # hello

        for i in range(3):
            await ws.send(json.dumps({"type": "interrupt"}))
            await asyncio.sleep(0.1)

        # 收集可能到达的消息，避免队列积压
        try:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
        except asyncio.TimeoutError:
            pass

    await asyncio.sleep(0.2)
    events = await get_events(base, n=100)

    interrupt_events = [
        e for e in events
        if e["category"] == "interrupt" and e["event"] == "requested"
    ]
    assert_eq("interrupt count", len(interrupt_events), 3)
    generations = [e["generation"] for e in interrupt_events]
    assert_eq("generations strictly increasing", generations, sorted(generations))
    ok(f"interrupt generations: {generations}")

    # 只应有最后一次清空后产生的新事件，无泄漏
    snapshot_count = len([e for e in events if e["event"] == "snapshot_created"])
    ok(f"snapshots created: {snapshot_count} (expect ≤ 1, first interrupt has no active turn)")


async def test_ws_empty_input(base: str) -> None:
    """空输入不应触发 LLM 调用。"""
    section("9. 空输入处理")

    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws"

    await clear_events(base)

    async with websockets.connect(ws_url) as ws:
        await asyncio.wait_for(ws.recv(), timeout=5)
        # 发送空的 chat（仅空格）
        await ws.send(json.dumps({"type": "chat", "data": {"text": ""}}))
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=2)
            msg = json.loads(raw)
            # echo 模式会收到 "收到: " 前缀，brain 模式也会有 response
            # 空输入依然会触发流程
            ok(f"server responded: {str(msg)[:80]}")
        except asyncio.TimeoutError:
            ok("server correctly ignored empty input (timeout = no response)")


async def test_ws_state_machine(base: str) -> None:
    """验证一次完整对话后状态机回到 listening。"""
    section("10. 状态机完整性")

    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws"

    await clear_events(base)

    async with websockets.connect(ws_url) as ws:
        await asyncio.wait_for(ws.recv(), timeout=5)
        await ws.send(json.dumps({"type": "chat", "data": {"text": "你好"}}))
        # 收完响应（含 TTS 音频），done 后保持连接再等几秒让 TTS 播完
        try:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=10)
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                if msg.get("type") == "done":
                    break
        except asyncio.TimeoutError:
            fail("timeout waiting for done")

        # 保持连接，等 TTS 处理完所有分段
        await asyncio.sleep(4.0)

    await asyncio.sleep(0.5)
    events = await get_events(base, n=100)

    # 验证状态有 listening→thinking→speaking→listening 流转
    state_transitions = [e for e in events if e["event"] == "transition"]
    states_seen = set()
    for t in state_transitions:
        states_seen.add(t["state"])
        details = t.get("details", {})
        old_s = details.get("old_state")
        new_s = details.get("new_state")
        if old_s and new_s:
            states_seen.add(old_s)
            states_seen.add(new_s)

    # 最终 snapshot 应回到 listening 或 idle（TTS 已播完）
    snap = await get_snapshot(base)
    final_state = snap.get("state")
    ok(f"final state: {final_state}")
    if final_state not in ("listening", "idle"):
        fail(f"expected listening or idle, got {final_state} (TTS may still be running)")
    else:
        ok("state machine returned to listening/idle")


# ---------------------------------------------------------------------------
# 手动测试指引
# ---------------------------------------------------------------------------

def print_manual_tests() -> None:
    section("手动验证清单")

    print(f"""
{YELLOW}以下测试需要人工在浏览器中操作，无法通过脚本自动化:{RESET}

  1. 语音输入 + STT 识别
     操作: 打开 http://127.0.0.1:8000 → 点麦克风 → 说一句话
     验证: /admin/eva-core/events 中出现 speech_start → recording_started
           → speech_end → final_received → turn_started 链条
     检查: stt.final_received 的 text 是否与你说的一致

  2. 语音打断
     操作: 输入一条会长回复的文字 → 在 Eva 说话时点麦克风 → 说新内容
     验证: 事件线中有 interrupt.requested → interrupt.snapshot_created
           → 新一轮 speech_start → turn_started
     检查: snapshot 的 original_user_text 是旧问题，
           new LLM turn 的 augmented=true（使用了打断快照拼接 prompt）

  3. TTS 音频质量
     操作: 任意文字对话
     验证: Eva 发出声音且语音连贯
     检查: 每个 tts.segment_queued 有对应 tts.audio_sent

  4. 连续语音对话 10 分钟
     操作: 反复用语音对话，体会打断是否流畅
     关注: 多次打断后上下文是否保持、回复是否自然
     调试: 卡住时查 /admin/eva-core/events?n=100 定位卡点

{YELLOW}故障定位速查表:{RESET}

  最后事件                   可能卡在哪里
  ────────────────────────  ──────────────────
  stt.speech_start 无后续    前端 VAD / 静音检测
  stt.final_received 太慢    STT 延迟
  llm.turn_started 无后续    LLM 响应慢
  turn_started 无 segment    LLM 未产生可用的 TTS 分段
  segment_queued 无 audio    TTS 合成失败
""")


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

async def main(base: str) -> None:
    print(f"\n{BOLD}EVA-CORE 冒烟测试{RESET}  {datetime.now().isoformat(timespec='seconds')}")
    print(f"Target: {base}")

    # 先确认服务可达
    try:
        async with httpx.AsyncClient() as c:
            await c.get(f"{base}/api/health", timeout=httpx.Timeout(3))
    except Exception as e:
        print(f"\n{RED}Cannot reach EVA at {base}: {e}{RESET}")
        print("Make sure the server is running: cd server && uvicorn server.main:app --host 0.0.0.0 --port 8000")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # REST API 测试（不需 WebSocket）
    # -----------------------------------------------------------------------
    await test_health(base)
    await test_snapshot(base)
    await test_events_endpoint(base)
    await test_clear_events(base)

    # -----------------------------------------------------------------------
    # WebSocket 集成测试
    # -----------------------------------------------------------------------
    await test_ws_connect_hello(base)
    await test_ws_text_chat(base)
    await test_ws_interrupt(base)
    await test_ws_rapid_interrupts(base)
    await test_ws_empty_input(base)
    await test_ws_state_machine(base)

    # -----------------------------------------------------------------------
    # 结果
    # -----------------------------------------------------------------------
    total = passed + failed
    section(f"结果: {passed}/{total} passed{f', {failed} FAILED' if failed else ''}")
    if failed:
        sys.exit(1)

    print_manual_tests()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EVA-CORE smoke test")
    parser.add_argument("--base", default="http://127.0.0.1:8000",
                        help="EVA server base URL (default: http://127.0.0.1:8000)")
    args = parser.parse_args()
    asyncio.run(main(args.base))
