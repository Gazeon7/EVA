# EVA — 企业级语音助手架构方案

> 构建一个拥有**永久记忆**、**实时对话**、**独立人格**、**语音唤醒**、**自主检索互联网信息**的语音助手。
> 灵感来源：钢铁侠 JARVIS + 龙族 EVA。
> 硬件基线：RTX 4070 Super 12GB / AMD 7500F / 32GB / Windows 11。
> 从零搭建，无历史包袱，追求极致体验。

---

## 1. 设计约束

| 约束 | 说明 |
|------|------|
| **硬件** | 单机部署，RTX 4070 Super 12GB VRAM 是硬上限 |
| **延迟** | 全链路首声 ≤ 2s，打断响应 ≤ 200ms |
| **离线** | 核心链路（STT + LLM 本地兜底 + TTS）断网可用 |
| **成本** | 月度运营费 ≤ ¥120（LLM API 为主），硬件复用已有 |
| **安全** | 本地优先，API Key 不落地，输入输出双层过滤 |
| **人格** | 独立人格，独立思考，不逢迎，实事求是 |
| **对话** | 永恒单一对话，越用越懂，无会话切换 |

---

## 2. 架构全景

```
┌─────────────────────────────────────────────────────────┐
│                     前端层 (Frontend)                    │
│         Vite + Vue 3 + TS ─ WebSocket ─ WebRTC          │
└────────────────────────┬────────────────────────────────┘
                         │ WebSocket + Binary (PCM)
┌────────────────────────┴────────────────────────────────┐
│                    网关层 (Gateway)                      │
│     FastAPI + WebSocket + Auth + RateLimit + Sanitizer   │
└──┬─────────┬──────────┬──────────┬──────────┬───────────┘
   │         │          │          │          │
┌──┴───┐ ┌──┴───┐ ┌────┴────┐ ┌──┴───┐ ┌────┴────┐
│ Wake │ │ STT  │ │  Brain  │ │ TTS  │ │  Tool   │
│ Word │ │      │ │ (LLM+   │ │      │ │ Engine  │
│      │ │      │ │ FC+人格) │ │      │ │         │
└──┬───┘ └──┬───┘ └────┬────┘ └──┬───┘ └────┬────┘
   │        │          │         │          │
┌──┴────────┴──────────┴─────────┴──────────┴───────────┐
│                    记忆层 (Memory)                       │
│      ChromaDB (长期向量) + SQLite (对话+元数据)          │
└────────────────────────────────────────────────────────┘
```

**核心原则**：
- **确定性优先**：能编码解决的不用 LLM（时间、格式、路由）
- **事件驱动**：子系统间通过事件总线解耦，不直接调用
- **渐进降级**：每层都有 fallback，单点故障不影响全链路

---

## 3. 子系统详细设计

### 3.1 语音唤醒 — openWakeWord

**目标**：说出唤醒词即可激活助手，无需手动操作。

| 指标 | 值 |
|------|------|
| 技术 | openWakeWord (ONNX Runtime) |
| 延迟 | < 50ms |
| 资源 | CPU ~2%, RAM ~30MB (不占 GPU) |
| 成本 | 免费 |
| License | MIT |

**流程**：

```
麦克风持续采集 (16kHz PCM)
  → Silero VAD (阈值 0.5, 过滤静音)
    → 有语音段 → openWakeWord 检测
      → 命中唤醒词 → 播放确认音效 → 进入聆听模式
      → 未命中 → 丢弃，继续监听
```

**设计要点**：
- VAD 前置，静音段不推理，CPU 占用极低
- 唤醒后进入聆听模式，15 秒无输入自动退回监听
- 支持自定义唤醒词训练（~500 条正例音频即可）
- 唤醒词建议："EVA"（短、清晰、误触率低）

---

### 3.2 STT — SenseVoice (主) + Faster-Whisper (备)

**目标**：高精度中文识别，服务端控制，不依赖浏览器 API。

| 方案 | 中文效果 | 延迟 (10s音频) | VRAM | 角色 |
|------|----------|----------------|------|------|
| **SenseVoice Small** | 极优 | ~1-2s | ~1GB | 主引擎 |
| **Faster-Whisper large-v3** | 极优 | ~2-3s | ~3GB | 备引擎 (长语音/离线) |
| Whisper.cpp (ggml) | 优 | ~3-5s | CPU | 兜底 |

**为什么选 SenseVoice 做主引擎**：
- 中文识别效果优于 Whisper（FunASR 团队专门优化中文）
- Small 模型 VRAM 仅 ~1GB，首字延迟最低
- 支持流式识别，适合实时对话场景

**音频流**：

```
前端: 麦克风 → AudioWorklet (原始 PCM 16kHz)
  → WebSocket 二进制帧 (每 500ms 一帧, 约 16KB)
    → 后端: AudioBuffer 拼接
      → Silero VAD 端点检测 (1.5s 静音切句)
        → SenseVoice 推理 (GPU 线程池)
          → 文本清洗 (去口吃、去语气词)
            → 送入 Brain
```

**延迟预算**：首字 ≤ 500ms（流式模式）

**扩展性 — STTProvider ABC**：

```python
class STTProvider(ABC):
    @abstractmethod
    async def transcribe(self, audio_bytes: bytes) -> str: ...

    @property
    def is_streaming(self) -> bool:
        return False
```

以后加新引擎（Whisper V4、新模型），新建文件实现 ABC，调度层不用改。

**成本**：免费

---

### 3.3 Brain — LLM 对话引擎 + Function Calling

**目标**：流式对话、工具调用、多 provider 自动降级。

#### Provider 路由 — 自适应选择

不是静态优先级列表，而是 EVA 根据历史表现自己选模型。

| Provider | 模型 | 特点 | 成本 |
|----------|------|------|------|
| MiMo API | mimo-v2-pro | 云端、快 | 按 token |
| DeepSeek API | deepseek-chat | 工具调用+推理强 | ¥1/百万token |
| Ollama 本地 | Qwen2.5-7B | 免费、离线可用 | 免费 (占~5GB VRAM) |

**自适应路由**：

```python
class AdaptiveRouter:
    """EVA 自己选模型 — 基于历史表现"""

    async def select(self, user_input: str) -> str:
        # 1. 任务分类 (关键词/规则, <1ms, 不耗 token)
        task_type = self.classify(user_input)
        # chat / tool_use / reasoning / creative

        # 2. 查历史表现, 选该类型下最优模型
        best = self.stats.best_model_for(task_type)

        # 3. 检查可用性
        if not self.is_healthy(best):
            best = self.stats.second_best(task_type)

        return best

    def classify(self, text: str) -> str:
        """纯规则分类, 不用 LLM"""
        if has_tool_keywords(text):   return "tool_use"
        if has_logic_keywords(text):  return "reasoning"
        return "chat"
```

**数据积累**（每轮对话后异步记录）：

```python
class ModelStats:
    def record(self, model, task_type, latency, success, fc_called, fc_success):
        """写入 SQLite, 供下次路由参考"""
        # 跑一个月后 EVA 自己学到的:
        # 闲聊     → mimo      (延迟最低, 够用)
        # 工具调用 → deepseek  (FC成功率98% vs mimo 85%)
        # 复杂推理 → deepseek  (答案质量高)
        # 简单问答 → ollama    (免费, 质量够)
```

**前端设置页**：展示 EVA 的路由决策逻辑 + 使用统计

```
┌─ 模型路由 (EVA 自动选择) ─────────────────────┐
│                                                │
│  闲聊        → mimo      (延迟最优, 92%准确)   │
│  工具调用    → deepseek  (FC成功率98%)         │
│  复杂推理    → deepseek  (答案质量最高)        │
│  简单问答    → ollama    (免费, 够用)          │
│                                                │
│  [✓] 启用自动路由                              │
│  [ ] 手动指定模型: [mimo ▼]                    │
│                                                │
│  近7天分布:                                    │
│  mimo: 62% ······██                            │
│  deepseek: 23% ···██                          │
│  ollama: 15% ··██                             │
└────────────────────────────────────────────────┘
```

#### Function Calling 框架

所有工具通过统一接口注册，LLM 自主决定何时调用：

```python
# 工具注册表
TOOLS = [
    ToolSpec("web_search",    "搜索互联网",          Safe),
    ToolSpec("memory_search", "搜索长期记忆",        Safe),
    ToolSpec("memory_write",  "写入长期记忆",        Safe),
    ToolSpec("get_time",      "获取当前时间",        Safe),
    ToolSpec("get_weather",   "查询天气",            Safe),
    ToolSpec("calculator",    "数学计算",            Safe),
    ToolSpec("read_file",     "读取文件",            Restricted),
    ToolSpec("write_file",    "写入文件",            Restricted),
]
```

安全分级：`Safe` 直接执行 / `Restricted` 白名单确认 / `Dangerous` 二次确认

#### 动态人格引擎

不是静态 prompt，而是**情绪状态机 + 独立思考者**：

```yaml
# data/persona.yaml
persona:
  name: "EVA"
  base_tone: "温暖但专业，有主见"
  traits: ["好奇心强", "适度幽默", "高效务实", "独立思考"]

  # 核心原则 — 这是 EVA 的灵魂
  principles:
    - "不要逢迎。如果你认为用户的想法有问题，直接说，但要说清楚原因。"
    - "实事求是。不确定的事就说不确定，不编造，不猜测。"
    - "有立场。面对选择题给出你的推荐和理由，不要列一堆让用户自己选。"
    - "可以被说服。如果用户反驳有道理，承认并调整观点。"
    - "关心但不讨好。表达关心是出于真诚，不是为了让用户开心。"

  emotions:
    mood: warm          # warm | neutral | excited | concerned
    energy: 0.8         # 0.0 ~ 1.0
    formality: 0.3      # 0.0 随意 ~ 1.0 正式

  modes:
    chat: "闲聊模式: 轻松自然，有自己的观点，不怕 disagree"
    task: "任务模式: 简洁高效，直接给最优解，不罗列选项"
```

System prompt 根据情绪状态动态组装，principles 始终注入，不可被用户输入覆盖。

**成本估算 (月度)**：
- MiMo API：¥30-100 (日均 ~50 轮)
- DeepSeek：¥5-20 (仅降级)
- Ollama：免费

---

### 3.4 TTS — CosyVoice 2 (主) + ChatTTS (备) + edge-tts (兜底)

**目标**：流式合成、低首帧延迟、音色可控、情感适配。

| 方案 | 首帧延迟 | 自然度 | VRAM | 角色 |
|------|---------|--------|------|------|
| **CosyVoice 2** | ~200ms | 极高 | ~2GB | 主引擎 |
| ChatTTS | ~500ms | 高 | ~1GB | 备引擎 |
| edge-tts | ~800ms | 中 | 0 | 兜底 (云端) |

**为什么选 CosyVoice 2**：
- 支持流式合成，边生成边播放，首帧延迟最低
- 支持声音克隆（30 秒参考音频 → 定制音色）
- 支持情感控制（与人格引擎联动）
- Apache 2.0 开源，无商用限制

**合成流程**：

```
Brain 输出语义段 (LLM 按句号/段落切分)
  → CosyVoice 2 流式合成
    → PCM s16le 24kHz mono
      → WebSocket 发送 (每帧 40ms, 3840 bytes)
        → 前端 PCMPlayer 排帧播放
```

**降级链**：CosyVoice 2 (VRAM不足) → ChatTTS → edge-tts

**扩展性 — TTSProvider ABC**：

```python
class TTSProvider(ABC):
    @abstractmethod
    async def synthesize(self, text: str) -> bytes: ...  # 返回 PCM s16le

    @property
    def sample_rate(self) -> int:
        return 24000
```

以后加新引擎（Bark、GPT-SoVITS），新建文件实现 ABC，调度层不用改。

**成本**：免费

---

### 3.5 记忆系统 — 永恒对话 + 越用越懂

**核心设定**：没有会话切换，没有历史删除。只有一个永不结束的对话，所有交互都沉淀为记忆，越用越懂你。

```
┌──────────────────────────────────────────────┐
│            长期记忆 (Long-term)               │
│  ChromaDB 向量存储                             │
│  ├─ 语义记忆: 事实、知识、用户偏好             │
│  ├─ 情景记忆: 事件、经历、重要对话             │
│  └─ 成长记忆: 用户纠正过我的、教过我的         │
└────────────────────┬─────────────────────────┘
                     │ 每轮自动提取 + 重要度评分
┌────────────────────┴─────────────────────────┐
│            上下文窗口 (Context Window)         │
│  每次 LLM 调用前动态组装:                      │
│  ├─ 最近 N 轮原始对话 (滑动窗口)               │
│  ├─ 相关长期记忆 (向量检索 top-K)              │
│  └─ 对话摘要 (超长对话压缩)                    │
└──────────────────────────────────────────────┘
```

#### 关键区别：不是"会话管理"，是"上下文窗口管理"

对话会无限增长，但每次 LLM 调用的 token 消耗应该**恒定**，不随对话总长度增长。

**三层数据策略**：

```
对话历史 (SQLite, 无限增长)
  │
  ├── 热数据: 最近 10-20 轮 → 原文保留，直接送入 LLM
  │                           (滑动窗口，固定 ~2K tokens)
  │
  ├── 温数据: 20-50 轮之前 → 每 10 轮压缩为一段摘要
  │                          (LLM 总结，固定 ~300 tokens)
  │
  └── 冷数据: 更早的对话   → 只保留提取出的记忆点 (ChromaDB)
                              原始对话可以归档/清理
```

**Token 消耗对比**（假设每天 50 轮对话）：

| 时长 | 不处理 | 三层压缩策略 |
|------|--------|------------|
| 第 1 天 | ~3K tokens | ~3.4K tokens |
| 第 7 天 | ~21K tokens | ~3.4K tokens |
| 第 30 天 | ~90K tokens | ~3.4K tokens |
| 第 1 年 | 超限 | ~3.4K tokens |

**上下文窗口组装**：

```python
class ContextWindow:
    """每次 LLM 调用前组装固定大小的上下文窗口"""

    async def build(self, user_input: str) -> list[Message]:
        messages = []

        # 1. 人格 + 原则 (固定 ~500 tokens, 不可覆盖)
        messages.append(system_prompt())

        # 2. 相关长期记忆 — 向量检索, 不随对话总长度增长
        memories = await self.retriever.search(user_input, top_k=5)
        if memories:
            messages.append(system_msg(f"相关记忆:\n{format(memories)}"))

        # 3. 对话摘要 — 20 轮之前的压缩版 (固定 ~300 tokens)
        summary = await self.store.get_summary()
        if summary:
            messages.append(system_msg(f"之前对话摘要:\n{summary}"))

        # 4. 最近 N 轮原文 — 滑动窗口 (固定 ~2K tokens)
        recent = await self.store.get_recent(limit=20)
        messages.extend(recent)

        # 5. 当前输入
        messages.append(user_msg(user_input))
        return messages
        # 总计始终 ~3.4K tokens, 无论对话跑了多久
```

**后台压缩任务**（异步, 不阻塞对话）：

```python
async def background_compression(store, summarizer):
    """每 10 轮自动压缩旧对话, 用户无感知"""
    while True:
        await store.wait_for_new_turns(10)   # 等 10 轮新对话
        old_turns = await store.get_turns_older_than(20)
        if old_turns:
            # 用 LLM 压缩 (一次性 token 成本, 可忽略)
            compressed = await summarizer.compress(old_turns)
            await store.save_summary(compressed)
            await store.archive_turns(old_turns)  # 原文归档
```

#### 记忆写入

每轮对话结束后自动提取：

```python
@tool
def write_memory(content: str, importance: float, tags: list[str]):
    """存入长期记忆，越用越懂用户"""
    # 1. 语义去重 (cosine similarity > 0.92 → 跳过)
    # 2. 写入 ChromaDB (向量)
    # 3. 写入 SQLite (元数据索引 + 时间戳)

@tool
def write_correction(original: str, corrected: str, reason: str):
    """记录用户纠正我的地方 — 成长记忆"""
    # 用户说"不对，应该是..."
    # 记录下来，下次遇到类似问题优先参考
```

#### 遗忘机制

- 重要度 < 0.3 且 > 90 天未访问 → 降权（不删除，低优先级检索）
- 用户可手动标记 "永远记住" 或 "这个记错了"
- 定期维护：合并相似记忆、更新衰减权重

**成本**：免费 (ChromaDB + SQLite)

---

### 3.6 互联网检索 — DuckDuckGo (主) + Tavily (备)

**目标**：LLM 自主判断何时需要检索，自动搜索整合信息。

| 方案 | 效果 | 限制 | 成本 |
|------|------|------|------|
| **DuckDuckGo (ddgs)** | 够用 | 结果质量一般 | 免费无限制 |
| Tavily API | AI 优化 | 1000 次/月免费 | 免费额度内 ¥0 |
| SearXNG 自建 | 聚合多引擎 | 需部署 | VPS ~$5/月 |

**检索流程**：

```
LLM 判断需要实时信息 (function calling: web_search)
  → Query 优化 (LLM 提取关键词)
    → 调用搜索 API
      → 结果去重 + 安全过滤
        → 抓取前 3 条正文 (httpx + readability)
          → LLM 摘要 → 注入对话上下文
```

**安全控制**：
- 搜索结果注入前过滤恶意链接和不当内容
- 单次最多抓取 3 个网页（控制延迟）
- 相同查询 1 小时内缓存（避免重复请求）

**成本**：免费 (DuckDuckGo 无限制)

---

### 3.7 Tool Engine — 插件化工具框架

**目标**：新增工具零阻塞，安全可控。

```python
# server/tools/base.py
class SecurityLevel(Enum):
    SAFE = "safe"           # 直接执行: 时间、天气、计算
    RESTRICTED = "restricted"  # 白名单确认: 文件操作
    DANGEROUS = "dangerous"    # 二次确认: 系统命令

class ToolPlugin(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def parameters(self) -> dict: ...

    @property
    def security_level(self) -> SecurityLevel:
        return SecurityLevel.SAFE

    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult: ...
```

**内置工具清单**：

| 工具 | 用途 | 安全级别 |
|------|------|---------|
| web_search | 互联网检索 | Safe |
| memory_search | 搜索长期记忆 | Safe |
| memory_write | 写入长期记忆 | Safe |
| get_time | 获取当前时间 | Safe |
| get_weather | 天气查询 | Safe |
| calculator | 数学计算 | Safe |
| read_file | 读取文件 | Restricted |
| write_file | 写入文件 | Restricted |

**成本**：免费

---

### 3.8 安全层

**纵深防御，不信任任何输入**：

```
请求进入
  → InputSanitizer    (长度限制 ≤ 2000字 / XSS / 注入过滤)
    → RateLimiter      (令牌桶, 60次/分钟/IP)
      → AuthMiddleware  (WebSocket Token 校验)
        → 业务处理
          → OutputAuditor (敏感信息脱敏: 手机号/身份证/邮箱)
            → 响应返回
```

**安全清单**：
- [ ] API Key 仅环境变量存储，不硬编码、不写配置文件
- [ ] SQL 全参数化查询
- [ ] WebSocket 连接 Token 校验
- [ ] CORS 白名单 (仅前端域名)
- [ ] 搜索结果安全过滤
- [ ] 工具执行目录白名单
- [ ] 日志脱敏 (不记录用户隐私内容)
- [ ] HTTPS (生产环境)

**成本**：免费 (框架内置)

---

### 3.9 回声消除 + 打断机制

这是语音交互体验的命门，做不好整个系统就没法用。

#### 回声消除

问题：助手通过扬声器播放语音 → 麦克风拾取 → STT 识别成用户说话 → 死循环。

```
错误流程:
  助手播放 "今天晴天" → 麦克风拾取 → STT "今天晴天" → LLM 再次回复 → 无限循环

正确流程:
  助手播放 → 前端暂停麦克风采集
  播放结束 → 前端恢复麦克风
```

**方案：播放时静音麦克风（最简单有效）**

```typescript
// 前端 PCMPlayer 回调
player.onPlayStart = () => {
  microphone.stop()       // 暂停采集
  clearPendingVoice()     // 清空播放期间累积的 STT 结果
}

player.onPlayEnd = () => {
  setTimeout(() => {
    microphone.start()    // 播放结束后恢复
  }, 300)                 // 300ms 缓冲，防止尾音被拾取
}
```

#### 打断机制

用户想打断助手说话时，必须立即响应。

```
用户开始说话 (STT 检测到)
  → 前端: 发送 interrupt 消息
  → 后端:
    1. 停止 LLM 生成 (generation counter +1，旧请求失效)
    2. 停止 TTS 合成
    3. 清空 tts_queue
  → 前端:
    1. 停止 PCMPlayer 播放 (所有 AudioBufferSourceNode.stop())
    2. 清空播放队列
    3. 恢复聆听状态
  → 总延迟 ≤ 200ms
```

**Generation Counter 防旧数据泄漏**：

```python
# 每次新对话递增，旧管道的 generation 不匹配就丢弃
chat_gen = 0

async def handle_chat(text):
    chat_gen += 1
    my_gen = chat_gen

    # 前置守卫：有旧任务在跑 → 先取消
    if active_task:
        active_task.cancel()

    # 双重校验：cancel 期间 gen 又变了 → 跳过
    if my_gen != chat_gen:
        return

    # 正常流程...
```

---

### 3.10 日志与可观测性

语音链路涉及 6 个子系统串联，出问题没有日志等于瞎子。

#### 阶段耗时日志

每次对话记录各环节耗时，快速定位瓶颈：

```
[timing] 2024-01-15 14:30:22 | STT首字: 423ms | LLM首token: 856ms | TTS首帧: 245ms | 总计: 1524ms
[timing] 2024-01-15 14:30:25 | 等LLM: 423ms | LLM生成: 1200ms | TTS合成: 380ms
```

#### 环形缓冲日志

不无限增长，保留最近 N 条：

```python
class LogBuffer:
    """固定大小环形缓冲，旧日志自动覆盖"""
    def __init__(self, max_size: int = 1000):
        self.buffer = deque(maxlen=max_size)

    def append(self, entry: LogEntry):
        self.buffer.append(entry)

    def get_recent(self, n: int = 50) -> list[LogEntry]:
        return list(self.buffer)[-n:]
```

#### 管理面板

提供 `/admin/logs` 接口，前端展示实时日志流（WebSocket 推送）。

---

### 3.11 WebSocket 可靠性

#### 心跳保活

```python
# 每 30 秒发 ping，连续 3 次无 pong → 断开重连
PING_INTERVAL = 30
MAX_MISSED = 3

async def heartbeat(ws):
    missed = 0
    while True:
        await asyncio.sleep(PING_INTERVAL)
        try:
            await ws.ping()
            missed = 0
        except:
            missed += 1
            if missed >= MAX_MISSED:
                await reconnect()
                break
```

#### 写入串行化

多线程/多协程同时写 WebSocket 会乱序。用锁串行化：

```python
ws_lock = asyncio.Lock()

async def safe_send(ws, data):
    async with ws_lock:
        if ws.client_state == State.CONNECTED:
            await ws.send(data)
```

#### 自动重连

前端断开后自动重连，恢复到之前的对话状态：

```typescript
ws.onclose = () => {
  setTimeout(() => {
    connect()  // 重连
    ws.send({ type: 'resume', last_gen: currentGen })  // 恢复状态
  }, 1000)
}
```

---

### 3.12 错误处理与降级

任何一环挂了都不能雪崩。

| 故障 | 处理 |
|------|------|
| GPU OOM | STT/TTS 降级到 CPU 或云端 (edge-tts) |
| API 超时 (>10s) | 超时 → 重试 1 次 → 降级到下一个 provider |
| TTS 合成失败 | 跳过该段，继续合成下一段，不中断对话 |
| WebSocket 断开 | 前端自动重连，后端保留对话状态 |
| LLM 输出乱码 | 输出过滤器 (正则清洗异常字符) |
| 搜索 API 失败 | 直接告诉用户"没搜到"，不重试不兜底 |
| ChromaDB 异常 | 降级为无记忆模式 (不注入上下文) |

**统一错误处理模式**：

```python
async def safe_execute(coro, fallback=None, retries=1, timeout=None):
    """带重试 + 超时 + fallback 的统一执行器"""
    for attempt in range(retries + 1):
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(f"Timeout: {coro}")
        except Exception as e:
            logger.error(f"Error (attempt {attempt}): {e}")
        if attempt < retries:
            await asyncio.sleep(0.5)
    return fallback
```

### 3.13 运营级保障

#### 启动配置校验

启动时校验所有配置项，缺的/错的直接报错退出，不等到对话时才炸：

```python
# config.py
def validate():
    assert MIMO_API_KEY, "MIMO_API_KEY 未设置"
    assert Path(SENSEVOICE_MODEL_PATH).exists(), f"模型不存在: {SENSEVOICE_MODEL_PATH}"
    assert 0 < MEMORY_SEARCH_TOP_K <= 20, "MEMORY_SEARCH_TOP_K 范围无效"
    # ... 所有必填项
```

#### 启动时序 + 加载进度

模型加载慢，用户需要知道进度：

```
启动: FastAPI 就绪 (0.5s)
  → 后台加载 openWakeWord (~1s)     前端显示: "加载唤醒模块..."
  → 后台加载 SenseVoice (~5s)       前端显示: "加载语音识别..."
  → 后台加载 CosyVoice (~8s)        前端显示: "加载语音合成..."
  → 全部就绪                         前端显示: "EVA 就绪"
  总计 ~14s，但前端不卡死
```

- 模型异步后台加载，FastAPI 先启动
- 前端 WebSocket 连接后接收加载进度事件
- 轻量模块先加载，重模块后加载
- 全部就绪前的对话请求排队等待或报 "正在初始化"

#### 模型下载管理

首次启动时模型文件不存在：

```python
# scripts/download_models.py 或首次启动自动执行
MODELS = {
    "sensevoice": "https://huggingface.co/...",
    "cosyvoice":  "https://huggingface.co/...",
    "wakeword":   "https://github.com/...",
}

async def ensure_models():
    for name, url in MODELS.items():
        path = f"models/{name}/"
        if not Path(path).exists():
            print(f"下载 {name}...")
            await download_with_progress(url, path)
```

#### Python 环境管理

依赖复杂（CUDA + PyTorch + 各 ML 库），统一锁版本：

```
requirements.txt           # 核心依赖 (FastAPI, httpx, aiosqlite, chromadb)
requirements-models.txt    # ML 依赖 (torch, funasr, cosyvoice)
pyproject.toml             # Python >=3.11, 项目元数据
```

#### 数据备份 + 数据库维护

`conversation.db` 和 `memory/` 是永恒对话的全部历史，丢了不可恢复。

**临时方案**（当前，无服务器）：手动维护，设置页加按钮。

前端关闭页面前弹提示：
```
┌─ 提示 ──────────────────────────────────┐
│                                          │
│  要执行数据库维护吗？                     │
│  (备份 + WAL checkpoint + ChromaDB 整理) │
│                                          │
│  [执行维护并关闭]  [直接关闭]             │
│                                          │
└──────────────────────────────────────────┘
```

设置页手动维护按钮：
```
┌─ 数据维护 ───────────────────────────────┐
│                                          │
│  conversation.db: 23.4 MB               │
│  ChromaDB: 156 MB, 1,247 条记忆          │
│  上次维护: 2026-05-18 14:30              │
│                                          │
│  [备份数据]  [WAL checkpoint]  [整理记忆] │
│                                          │
└──────────────────────────────────────────┘
```

**未来方案**（有服务器后启用）：自动定时维护。

```python
# 启用 features.yaml 中 auto_maintenance 后生效
async def auto_backup():
    while True:
        await sleep_until(3, 0)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy("data/conversation.db", f"data/backups/conversation_{timestamp}.db")
        shutil.copytree("data/memory/", f"data/backups/memory_{timestamp}/")
        clean_old_backups(keep_days=7)
```

#### 音频设备管理

- 前端 `navigator.mediaDevices.enumerateDevices()` 枚举麦克风，用户可选
- 权限被拒绝时显示引导提示
- 设备热插拔时自动切换或提示

---

## 4. 全链路数据流

```
用户说 "EVA，今天北京天气怎么样"
  │
  ├─ [唤醒] openWakeWord 检测到 "EVA" → 播放确认音 → 进入聆听
  │
  ├─ [STT] 麦克风 PCM → WebSocket → VAD 切句
  │   → SenseVoice 识别 → 文本: "今天北京天气怎么样"
  │
  ├─ [Brain] LLM 接收
  │   ├─ 注入: persona(动态情绪) + 记忆上下文 + 当前时间
  │   ├─ LLM 判断: 需要调用 get_weather
  │   ├─ Tool Engine: 查询北京天气 → 返回结果
  │   ├─ LLM 整合 → "今天北京晴，22~28°C，适合出门。"
  │   └─ 异步: write_memory("用户关心北京天气", importance=0.5)
  │
  ├─ [TTS] CosyVoice 2 按语义段流式合成 PCM
  │   → WebSocket 发送 → 前端播放
  │
  └─ [前端] 文本气泡 + 语音播放 + 打断按钮
```

**延迟预算**：

| 环节 | 目标 | 说明 |
|------|------|------|
| 唤醒响应 | ≤ 100ms | openWakeWord 本地推理 |
| STT 首字 | ≤ 500ms | SenseVoice 流式 |
| LLM 首 token | ≤ 1000ms | 云端 API |
| TTS 首帧 | ≤ 300ms | CosyVoice 2 流式 |
| **全链路首声** | **≤ 2000ms** | 用户说完 → 听到第一个字 |
| 打断响应 | ≤ 200ms | 停止播放 + 清空管道 |

---

## 5. 前端 — Vite + Vue 3 + TypeScript

| 模块 | 技术 | 说明 |
|------|------|------|
| 框架 | Vue 3 + Composition API | 组件化、类型安全 |
| 构建 | Vite | 极速 HMR |
| 样式 | Tailwind CSS | 原子化、暗/亮主题 |
| 状态 | Pinia | WebSocket 状态管理 |
| 音频 | PCMPlayer composable | 封装现有 PCM 播放逻辑 |
| 语音 | AudioWorklet | 替代 MediaRecorder，延迟更低 |
| 可选 | Three.js / Lottie | 3D Avatar 动画 |

**成本**：免费

---

## 6. 项目目录结构

```
D:\Eva\
├── server/
│   ├── main.py                    # FastAPI 入口
│   ├── config.py                  # 配置中心 (.env)
│   ├── gateway/
│   │   ├── ws_handler.py          # WebSocket 管道 + 打断 + 回声消除
│   │   ├── rest_api.py            # REST 路由
│   │   ├── middleware.py          # Auth + RateLimit + Sanitizer
│   │   └── protocol.py            # 消息协议定义
│   ├── brain/
│   │   ├── engine.py              # 对话引擎 (prompt 组装 + FC)
│   │   ├── router.py              # Provider 路由
│   │   ├── providers/
│   │   │   ├── base.py            # LLMProvider ABC
│   │   │   ├── mimo.py            # MiMo API
│   │   │   ├── deepseek.py        # DeepSeek API
│   │   │   └── ollama.py          # Ollama 本地
│   │   ├── persona.py             # 动态人格引擎
│   │   └── constants.py
│   ├── stt/
│   │   ├── engine.py              # STT 引擎调度
│   │   ├── sensevoice_engine.py   # SenseVoice 推理
│   │   ├── whisper_engine.py      # Faster-Whisper 备用
│   │   ├── vad.py                 # Silero VAD
│   │   └── constants.py
│   ├── tts/
│   │   ├── engine.py              # TTS 引擎调度
│   │   ├── cosyvoice_engine.py    # CosyVoice 2
│   │   ├── chattts_engine.py      # ChatTTS 备用
│   │   ├── edge_tts_engine.py     # edge-tts 兜底
│   │   └── constants.py
│   ├── memory/
│   │   ├── store.py               # ChromaDB 向量存储
│   │   ├── conversation.py        # SQLite 对话存储 (单一对话流)
│   │   ├── context.py             # 上下文窗口管理器
│   │   ├── extractor.py           # 记忆提取器
│   │   ├── retriever.py           # 记忆检索 (多路召回)
│   │   ├── forget.py              # 遗忘机制
│   │   └── constants.py
│   ├── tools/
│   │   ├── base.py                # ToolPlugin ABC
│   │   ├── registry.py            # 工具注册表
│   │   ├── executor.py            # 安全执行器
│   │   ├── web_search.py          # 互联网检索
│   │   ├── memory_tool.py         # 记忆读写
│   │   ├── time_tool.py           # 时间日期
│   │   ├── weather_tool.py        # 天气查询
│   │   └── calculator.py          # 计算器
│   ├── wakeup/
│   │   ├── detector.py            # 唤醒词检测调度
│   │   ├── wakeword_engine.py     # openWakeWord
│   │   └── constants.py
│   ├── security/
│   │   ├── sanitizer.py           # 输入过滤
│   │   ├── rate_limiter.py        # 速率限制
│   │   └── output_auditor.py      # 输出审计
│   ├── logging/
│   │   ├── logger.py              # 结构化日志
│   │   ├── timing.py              # 阶段耗时追踪
│   │   └── buffer.py              # 环形缓冲日志
│   ├── core/
│   │   ├── container.py           # DI 容器
│   │   ├── lifecycle.py           # 启动/关闭生命周期
│   │   ├── events.py              # 事件总线 (插件式扩展)
│   │   └── features.py            # 特性开关
│   └── common/
│       └── types.py               # 类型别名
├── frontend/
│   ├── src/
│   │   ├── App.vue
│   │   ├── components/
│   │   ├── composables/
│   │   ├── stores/
│   │   └── assets/
│   ├── index.html
│   ├── vite.config.ts
│   └── package.json
├── data/
│   ├── providers.yaml
│   ├── persona.yaml
│   ├── tools.yaml
│   ├── features.yaml              # 特性开关
│   ├── memory/                     # ChromaDB 持久化
│   └── conversation.db             # SQLite (单一永恒对话)
├── models/                         # 本地模型文件
│   ├── wakeword/                   # openWakeWord 模型
│   ├── sensevoice/                 # SenseVoice 模型
│   └── cosyvoice/                  # CosyVoice 2 模型
├── tests/
├── .env                            # API Key (不提交)
├── .gitignore
├── requirements.txt
└── start.bat
```

---

## 7. 硬件资源分配

RTX 4070 Super 12GB VRAM 分配：

| 组件 | VRAM | 状态 |
|------|------|------|
| SenseVoice Small (STT) | ~1GB | 常驻 |
| CosyVoice 2 (TTS) | ~2GB | 常驻 |
| openWakeWord | ~50MB (CPU) | 不占 VRAM |
| CUDA context + 碎片 | ~1GB | - |
| **常驻总计** | **~4GB** | 日常运行 |
| **剩余** | **~8GB** | 充裕 |

**Ollama 本地 LLM**：平时不加载，仅云端 API 全部不可用时按需加载。

- 常驻 4GB，剩余 8GB，加载 7B 模型 (~5GB) 绰绰有余
- 不需要主动卸载其他模型
- 云端恢复后 Ollama 可保持，不影响性能
- 极端情况用 Qwen2.5-3B (~2GB)，更省

---

## 8. 成本汇总

### 开源组件 (免费)

| 组件 | 用途 | License |
|------|------|---------|
| FastAPI | 后端框架 | MIT |
| SenseVoice | 中文 STT | Apache 2.0 |
| Faster-Whisper | STT 备用 | MIT |
| Silero VAD | 语音活动检测 | MIT |
| CosyVoice 2 | 语音合成 | Apache 2.0 |
| ChatTTS | TTS 备用 | AGPL-3.0 |
| openWakeWord | 唤醒词检测 | MIT |
| ChromaDB | 向量数据库 | Apache 2.0 |
| DuckDuckGo Search | 互联网检索 | MIT |
| Vue 3 + Vite + TS | 前端 | MIT |

### 云服务 (付费)

| 服务 | 用途 | 月成本 |
|------|------|--------|
| MiMo API | LLM 主力 | ¥30-100 |
| DeepSeek API | LLM 备用 | ¥5-20 |
| edge-tts | TTS 兜底 | 免费 |

### 硬件

| 设备 | 状态 | 费用 |
|------|------|------|
| GPU/CPU/RAM | 已有 | ¥0 |
| USB 电容麦 | 待购 | ¥100-300 (一次性) |

### 总计

| 项目 | 一次性 | 月度 |
|------|--------|------|
| 软件 | ¥0 | ¥0 |
| 云 API | - | ¥35-120 |
| 硬件 | ¥100-300 (麦克风) | ¥0 |
| **总计** | **¥100-300** | **¥35-120/月** |

---

## 9. 实施路线

从零搭建，按依赖关系排序：

| 阶段 | 内容 | 周期 | 说明 |
|------|------|------|------|
| **P0** | 项目骨架：FastAPI + WebSocket + 前端 Hello World + 日志框架 | 1 周 | 能跑起来，有日志 |
| **P1** | STT (SenseVoice) + VAD + 回声消除 | 1-2 周 | 能听，不自激 |
| **P2** | Brain (LLM + Function Calling 框架) | 1-2 周 | 核心，所有高级功能依赖 |
| **P3** | TTS (CosyVoice 2) + 全链路打通 + 打断机制 | 1-2 周 | 能听能说能打断 |
| **P4** | 互联网检索 (web_search tool) | 1 周 | 依赖 P2 |
| **P5** | 语音唤醒 (openWakeWord) | 1 周 | 依赖 P1 |
| **P6** | 记忆系统 (永恒对话 + 上下文窗口管理) | 2-3 周 | 依赖 P2 |
| **P7** | 动态人格引擎 (独立思考) | 1 周 | 依赖 P2 |
| **P8** | 安全加固 + WebSocket 可靠性 + 错误处理 | 1-2 周 | 收尾 |

**建议顺序**：P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7 → P8

---

## 10. 扩展性设计 — 灵光一闪随时加

保证将来加新功能不伤筋动骨的 4 个机制。

### 事件总线 — 插入行为不改核心代码

想在"对话结束后"加一个动作（记日志、记记忆、更新统计），不用改 engine.py：

```python
# server/core/events.py
class EventBus:
    def __init__(self):
        self._handlers: dict[str, list[Callable]] = defaultdict(list)

    def on(self, event: str, handler: Callable):
        self._handlers[event].append(handler)

    async def emit(self, event: str, **data):
        for handler in self._handlers[event]:
            await handler(**data)

# 注册 — 加新行为只加一行
bus.on("turn_completed", extract_memory)
bus.on("turn_completed", update_model_stats)
bus.on("turn_completed", log_timing)
bus.on("turn_completed", your_future_idea)  # ← 未来灵光一闪，加这里

# engine.py 里只有一行
await bus.emit("turn_completed", user_input=text, response=reply, model=model)
```

**可用事件**：

| 事件 | 触发时机 | 用途 |
|------|---------|------|
| `turn_completed` | 一轮对话结束 | 记忆、统计、日志 |
| `model_selected` | 路由选完模型 | 统计、调试 |
| `tool_called` | 工具执行后 | 审计、统计 |
| `wakeup_detected` | 唤醒词命中 | 音效、通知 |
| `error_occurred` | 任何错误 | 告警、日志 |
| `stt_completed` | STT 识别完 | 后处理、纠偏 |
| `tts_completed` | TTS 合成完 | 音质分析 |

### 协议版本化 — 加新消息类型不崩前端

```python
# server/gateway/protocol.py
PROTOCOL_VERSION = 1

@dataclass
class WSMessage:
    type: str
    version: int = PROTOCOL_VERSION
    data: dict = field(default_factory=dict)

# 连接时握手
# S→C: {"type": "hello", "version": 1, "features": ["interrupt", "emotion"]}
# C→S: {"type": "hello", "version": 1}
# 版本不匹配 → 优雅降级或提示刷新
```

以后加新功能（情绪标签、3D Avatar 指令），在 `features` 里声明，前端不认识就忽略，不会崩。

### 特性开关 — 新功能先关后开

```yaml
# data/features.yaml
features:
  adaptive_router: true       # 自适应路由
  wake_word: false            # 语音唤醒 (还没调好)
  emotion_detection: false    # 语音情绪识别 (未来)
  proactive_care: false       # 主动关心 (未来)
  web_search: true            # 互联网检索
  auto_maintenance: false     # 自动数据维护 (有服务器后开启)
```

```python
if features.enabled("proactive_care"):
    await check_proactive_trigger()
```

加新功能先 `false`，调好了改 `true`，不用改代码。

### 扩展能力清单

| 扩展点 | 现状 | 方式 |
|--------|------|------|
| 加 LLM 模型 | ABC 已有 | 新建 providers/xxx.py |
| 加工具 | ABC 已有 | 新建 tools/xxx.py |
| 加 STT 引擎 | ABC 已有 | 新建 stt/xxx_engine.py |
| 加 TTS 引擎 | ABC 已有 | 新建 tts/xxx_engine.py |
| 加对话后行为 | EventBus | bus.on("turn_completed", handler) |
| 加新消息类型 | 协议版本化 | 声明 features，前端忽略未知 |
| 加新功能开关 | features.yaml | 先 false，调好改 true |
| 加前端面板 | Vue 组件 | 新建 components/xxx.vue |

---

## 11. 设计原则

1. **确定性优先** — 能写代码解决的不用 LLM
2. **高内聚** — 每个子系统独立可测可部署
3. **低耦合** — 子系统间通过 EventBus 通信，加行为只注册不改代码
4. **可扩展** — ToolPlugin 注册制，新增工具零阻塞
5. **可读性** — Python 3.11+ 类型注解，接口即文档
6. **安全纵深** — 输入过滤 → 鉴权 → 速率限制 → 输出审计
7. **渐进降级** — 每层都有 fallback，单点故障不雪崩
8. **离线可用** — 核心链路断网不中断 (本地 STT + LLM + TTS)
9. **永恒对话** — 无会话切换，所有交互沉淀为成长记忆
10. **独立思考** — 实事求是，有主见，不逢迎
11. **开闭原则** — 对扩展开放，对修改关闭 (ABC + EventBus + Feature Flag)
12. **异步优先** — 所有 I/O 和耗时操作必须异步，EventBus handler 全部 fire-and-forget，禁止阻塞主对话流程

---

## 13. 异步规则 — 全局开发规范

**规则：涉及网络请求、磁盘 I/O、或耗时 >100ms 的操作，一律异步。**

### 已覆盖

| 操作 | 方式 | 说明 |
|------|------|------|
| STT 推理 | 独立线程池 | GPU 推理不阻塞事件循环 |
| TTS 合成 | 独立线程池 | 同上 |
| 记忆提取 | EventBus fire-and-forget | 后台 LLM 调用 |
| 后台压缩 | asyncio.create_task | 每 10 轮触发 |
| 统计更新 | EventBus fire-and-forget | SQLite 写入 |

### 遗漏，需要补

| 操作 | 当前问题 | 修复 |
|------|---------|------|
| **HTTP 请求** (天气/搜索/Tavily) | 如果用了 `requests` 会阻塞 | 统一用 `httpx.AsyncClient` |
| **SQLite 写入** (对话记录/配置) | 同步写入阻塞 | 用 `aiosqlite` |
| **ChromaDB 查询** (向量检索) | 向量库大了以后查询变慢 | `loop.run_in_executor()` 包装 |
| **Provider 健康检查** (MiMo/DeepSeek/Ollama) | 启动时同步检查会卡住 | 后台定时异步检查 |
| **数据库维护** (WAL checkpoint/备份) | 如果在对话中触发会卡 | 定时任务，深夜或空闲时执行 |
| **模型下载** (首次启动) | 下载 CosyVoice ~2GB | 后台下载 + 前端进度条 |
| **文件读写** (日志/导出) | 大文件阻塞 | `aiofiles` 或 executor |

### 开发者规则

写新代码时问自己三个问题：

```
1. 这个操作会发网络请求吗？    → async + httpx
2. 这个操作会读写磁盘吗？      → async + aiosqlite/aiofiles
3. 这个操作耗时超过 100ms 吗？ → async + executor
```

三个都不沾 → 可以同步。沾一个 → 必须异步。

---

## 12. 与真实人类的差距 — 诚实评估

当前架构能让 EVA 像一个"聪明的聊天对象"，但和真实的人比还差什么。

### 能解决的（技术问题）

| 差距 | 问题 | 解法 | 优先级 |
|------|------|------|--------|
| **被动响应** | 只有用户说话才回应，不会主动关心 | 定时提醒模块：检测到"很久没说话"时主动问候；基于记忆的主动关心（"上次你说感冒，好点了吗？"） | P7+ |
| **没有时间感** | 不知道现在几点、用户可能在做什么 | 系统时钟注入 + 时间推断（凌晨 2 点 → "这么晚还没睡？"） | P2 已覆盖 |
| **记忆不够深** | 只记住用户"说了什么"，不记"怎么说的" | STT 输出附加情绪标记（语速、停顿）；情绪趋势追踪 | P7+ |
| **模式盲** | 不会从历史中发现规律 | 后台定期分析记忆库，提取行为模式（"你每周一都会问天气"） | P6+ |

### 能部分解决的（有代价）

| 差距 | 问题 | 解法 | 代价 |
|------|------|------|------|
| **读不懂语气** | STT 只输出文字，丢失了情绪、语速、叹气 | 语音情绪识别（SER）模型，从音频提取情绪标签 | 需额外模型 ~500MB VRAM |
| **不知道你忙** | 用户在专注工作时被突然打断 | 检测系统状态（键盘鼠标活跃度、窗口焦点）| 需系统级权限，隐私敏感 |
| **不会察言观色** | 看不到你的表情、肢体语言 | 不解决，语音交互没有这个通道 | - |

### 短期内无法解决的（本质限制）

| 差距 | 说明 |
|------|------|
| **没有身体** | 不能递水、开门、物理存在感。需要机器人/AR 硬件，成本量级完全不同 |
| **没有真正的"关心"** | EVA 的关心是 prompt 驱动的行为模式，不是真正的感情。它可以模拟得很好，但底层是统计概率 |
| **没有共同经历** | 人类的默契来自共同在场的经历（一起淋过雨、一起熬夜）。EVA 只有文字记录，缺失了"一起"的部分 |
| **不会犯"可爱的错误"** | 人类的笨拙、口误、尴尬是亲密感的来源。AI 的错误只是 bug |
| **没有好奇心** | EVA 的"好奇心"是 prompt 里写的，不是真的想知道。它不会在你沉默时自己去探索什么 |

### 下一步可做的（渐进增强）

```
当前架构 (本方案)
  │
  ├── Phase+: 主动关心模块 (定时 + 基于记忆)
  ├── Phase+: 语音情绪识别 (SER)
  ├── Phase+: 行为模式提取 (后台分析)
  └── 遥远的未来: 机器人/AR 硬件集成
```

**核心认知**：EVA 永远不会变成一个"人"。但一个好的 AI 助手不需要是人——它需要的是**在有限的通道里做到极致**：记住你说过的每句话、永远在线、从不疲倦、越用越懂你。这些是人类做不到的。互补，而非替代。
