# EVA

本地语音助手。FastAPI + WebSocket + Sherpa-ONNX 流式 STT + MiMo LLM + edge-tts。

## 当前状态

| 模块 | 状态 | 说明 |
|------|------|------|
| 文字对话 | 可用 | MiMo API 流式输出，多轮会话，SQLite 持久化 |
| STT | 可用 | Sherpa-ONNX Zipformer-Transducer 流式转写，边说边出字 |
| TTS | 可用 | edge-tts 按句合成，WS 二进制帧推送，前端队列播放 |
| 打断 | 可用 | EVA-CORE generation 门控，输出时直接插话，保留被打断上下文 |
| 声纹验证 | 可用 | Sherpa-ONNX CAM++ 嵌入 + 余弦相似度，过滤环境音误触发 |
| 语音唤醒 | 规划 | openWakeWord |
| 记忆系统 | 规划 | 三层架构：热数据(原文) + 温数据(摘要) + 冷数据(ChromaDB) |

## 更新日志

### 2026-05-24 — 运行时稳定性修复

**问题**：EVA 语音对话中存在三个严重 bug——LLM 卡死无超时、打断导致 generation 错位、TTS/chat 生命周期竞争导致状态不一致。

**修复**：

- **LLM 超时保护** (`server/brain/engine.py`)：`asyncio.wait_for` 包装协程，25 秒硬超时。保留已收到的部分回复。`finally` 中显式 `aclose()` 异步生成器。
- **Generation 门控修复** (`server/eva_core/runtime.py`)：`handle_stt_final` 捕获当前 generation 传入 `_run_chat_stream`，防止并发 interrupt 导致回调 generation 错位。`handle_speech_start` 打断条件从 `state == SPEAKING` 放宽为 `state not in (IDLE, USER_SPEAKING)`，覆盖 THINKING 状态下的打断。
- **TTS/chat 生命周期协调** (`server/eva_core/runtime.py`)：TTS `finally` 在 chat task 存活时不切状态；chat `finally` 在 TTS 已结束时统一切 LISTENING。消除两者竞争导致的状态漂移。
- **自动化测试** (`tests/test_voice_flow.py`)：7 组测试覆盖健康检查、WS 握手、文字对话、打断、多轮、打断后继续。全部通过。
- **调试流程图** (`docs/eva_voice_flow.html`)：完整语音对话流程图，含状态变更、函数调用、打断路径。

## 快速启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载模型（需联网）
python -c "
from sherpa_onnx import online_recognizer
# 模型会自动从 HuggingFace 下载，或手动放置到 data/models/
"

# 3. 配置 API Key
cp .env.example .env
# 编辑 .env，填入 MIMO_API_KEY

# 4. 启动
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

服务启动后访问 `http://localhost:8000`。

## 环境要求

- Python 3.11+
- Windows（可选 NVIDIA GPU，Sherpa-ONNX CPU 推理已满足实时需求）
- 麦克风（前端 Web Audio API）

## 项目结构

```
server/
├── main.py                     # FastAPI 入口，startup 初始化各引擎
├── config.py                   # 配置（.env + 默认值）
├── gateway/
│   ├── ws_handler.py           # WebSocket 连接管理
│   ├── protocol.py             # 消息协议（MsgType + WSMessage）
│   ├── rest_api.py             # REST 接口（健康检查、声纹注册、调试）
│   └── middleware.py           # CORS 中间件
├── eva_core/
│   ├── runtime.py              # 语音运行时：状态机、打断、generation 门控
│   ├── state.py                # RuntimeState 枚举
│   ├── turn.py                 # ActiveTurn / InterruptedTurn 数据结构
│   ├── segmenter.py            # LLM 输出 → TTS 句子切分
│   └── debug.py                # DebugTimeline 事件录制
├── brain/
│   ├── engine.py               # 对话引擎（LLM 流式 + 人格注入）
│   ├── provider.py             # LLM Provider 抽象 + MiMo/DeepSeek/Ollama
│   ├── persona.py              # 人格加载（persona.yaml）
│   ├── postprocess.py          # STT 后处理（同音词修正）
│   └── store.py                # SQLite 对话存储
├── stt/
│   ├── pipeline.py             # 流式 STT 管道 + 声纹验证并行
│   ├── sensevoice_engine.py    # Sherpa-ONNX StreamingEngine 封装
│   ├── voiceprint.py           # 声纹引擎（CAM++ 嵌入 + 余弦比对）
│   ├── vad.py                  # VAD 工具
│   └── constants.py            # SAMPLE_RATE 常量
├── tts/
│   ├── engine.py               # edge-tts 封装
│   └── accumulator.py          # 句子缓冲
├── core/
│   ├── events.py               # 事件总线
│   └── features.py             # 特性开关（features.yaml）
├── common/
│   └── types.py                # 共享类型
└── logging/
    ├── buffer.py               # 环形日志缓冲
    ├── logger.py               # 日志初始化
    └── timing.py               # 计时工具

frontend/
├── index.html                  # 主页面
├── app.js                      # WebSocket + 音频采集 + VAD + TTS 播放 + 声纹注册
├── style.css                   # 样式
└── debug.html                  # EVA-CORE 调试事件查看器

data/
├── persona.yaml                # 人格配置
├── providers.yaml              # LLM Provider
├── features.yaml               # 特性开关
├── corrections.yaml            # STT 同音词修正
├── models/                     # 模型文件（需下载）
│   ├── sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/
│   └── 3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
├── voiceprint.npy              # 声纹嵌入（注册后生成）
└── conversation.db             # 对话记录（自动生成）
```

## 配置

`.env` 文件：

```
MIMO_API_KEY=your_key
MIMO_BASE_URL=https://token-plan-cn.xiaomimomo.com/anthropic
DEEPSEEK_API_KEY=
STT_DEVICE=cuda
STT_LANGUAGE=
TTS_VOICE=zh-CN-XiaoxiaoNeural
VOICEPRINT_THRESHOLD=0.6
LOG_LEVEL=INFO
```

| 变量 | 说明 | 默认值 |
|------|------|--------|
| MIMO_API_KEY | MiMo API 密钥 | 必填 |
| DEEPSEEK_API_KEY | DeepSeek API 密钥（备选） | 空 |
| STT_DEVICE | STT 推理设备（cuda/cpu） | cuda |
| STT_LANGUAGE | STT 语言（空=自动，zh=中文，en=英文） | 自动 |
| TTS_VOICE | edge-tts 音色 | zh-CN-XiaoxiaoNeural |
| VOICEPRINT_THRESHOLD | 声纹余弦相似度阈值 | 0.6 |
| LOG_LEVEL | 日志级别 | INFO |

### 特性开关

`data/features.yaml`：

| 开关 | 默认 | 说明 |
|------|------|------|
| stt | true | 语音转文字 |
| tts | true | 文字转语音 |
| speaker_verification | false | 声纹验证（需先注册） |
| adaptive_router | true | LLM Provider 自适应路由 |
| web_search | true | 联网搜索 |
| wake_word | false | 语音唤醒（未实现） |
| emotion_detection | false | 情绪检测（未实现） |
| proactive_care | false | 主动关怀（未实现） |
| auto_maintenance | false | 自动维护（未实现） |

## WebSocket 协议

前端 ↔ 后端通过 WebSocket JSON 消息通信，PCM 音频和 TTS 音频通过二进制帧传输。

### 客户端 → 服务端

| type | data | 说明 |
|------|------|------|
| chat | `{text}` | 文字输入 |
| interrupt | - | 打断当前输出 |
| speech_start | - | 开始说话（VAD 触发） |
| speech_end | - | 结束说话（静音超时） |
| set_language | `{language}` | 切换 STT 语言 |

### 服务端 → 客户端

| type | data | 说明 |
|------|------|------|
| hello | `{version, features}` | 握手，告知可用特性 |
| user_text | `{text}` | 用户输入回显 |
| chunk | `{text}` | LLM 流式片段 |
| done | `{text}` | LLM 输出完成 |
| interrupted | - | 已打断 |
| error | `{message}` | 错误 |
| stt_partial | `{text}` | STT 流式临时结果 |
| stt_final | `{text}` | STT 最终结果 |
| voiceprint_accept | - | 声纹验证通过 |
| voiceprint_reject | - | 声纹验证未通过，话语被丢弃 |

二进制帧（S→C）：TTS 音频（MP3），前端 `AudioContext` 解码播放。
二进制帧（C→S）：PCM 音频（16kHz mono int16），供 STT 引擎处理。

## REST API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 + WS 连接数 + 特性列表 |
| GET | `/api/features` | 特性开关状态 |
| POST | `/api/voiceprint/enroll` | 注册声纹（body 为 PCM 二进制） |
| GET | `/api/voiceprint/status` | 声纹状态（enrolled + configured） |
| DELETE | `/api/voiceprint` | 清除声纹 |
| GET | `/admin/logs?n=50` | 服务端日志 |
| GET | `/admin/eva-core` | EVA-CORE 运行时快照 |
| GET | `/admin/eva-core/events?n=100` | EVA-CORE 调试事件 |
| POST | `/admin/eva-core/events/clear` | 清空调试事件 |
| GET | `/admin/eva-core/debug` | 调试事件查看器页面 |
| GET | `/` | 前端页面 |

## EVA-CORE 运行时

EVA-CORE 是一个有状态的实时语音运行时，不再是传统的 STT → LLM → TTS 串行管道：

- **状态机**：`IDLE → LISTENING → USER_SPEAKING → THINKING → SPEAKING → LISTENING`
- **Generation 门控**：每次打断递增 generation，旧任务结果自动作废
- **打断保留上下文**：被打断的 LLM 输出会快照为 `InterruptedTurn`，下一轮自动注入
- **流式 STT**：Sherpa-ONNX 实时解码，每 150ms 推送 `stt_partial`
- **声纹并行**：录音开始后 500ms 内完成声纹校验，不增加感知延迟

## 设计文档

详细架构设计见 [ARCHITECTURE.md](ARCHITECTURE.md)。
里程碑清单见 [docs/milestones.md](docs/milestones.md)。
## License

Private
