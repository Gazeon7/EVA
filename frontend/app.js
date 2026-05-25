(() => {
    const statusDot = document.getElementById("status-dot");
    const statusText = document.getElementById("status-text");
    const messagesEl = document.getElementById("messages");
    const input = document.getElementById("input");
    const sendBtn = document.getElementById("send-btn");
    const micBtn = document.getElementById("mic-btn");
    const langSelect = document.getElementById("lang-select");
    const debugBtn = document.getElementById("debug-btn");
    const debugMenu = document.getElementById("debug-menu");
    const debugLogsBtn = document.getElementById("debug-logs-btn");
    let audioCtx = null;
    let mediaStream = null;
    let processor = null;

    // --- 统一状态机 ---
    const MicState = {
        IDLE: "idle",
        LISTENING: "listening",
        USER_SPEAKING: "user_speaking",
        EVA_BUSY: "eva_busy",
    };
    let micState = MicState.IDLE;
    let wakeWordEnabled = false;

    // --- 语音检测参数 ---
    const SILENCE_TIMEOUT_MS = 1200;
    const THRESHOLD_MULTIPLIER = 4;
    const PRE_BUFFER_MS = 500;
    const TTS_TAIL_GUARD_MS = 1000; // B4: TTS 播放结束后短暂屏蔽 VAD
    const TAIL_GUARD_THRESHOLD_MULT = 3; // 尾音保护期内使用 3 倍阈值，放行近场语音但过滤回声

    let energyThreshold = 0.02;
    let noiseFloor = 0.005;
    let noiseSamples = [];
    let silenceTimer = null;
    let lastTtsEndTime = 0;

    const preBufferFrames = Math.ceil(PRE_BUFFER_MS / (1024 / 16));
    let preBuffer = [];

    // --- TTS 播放状态 ---
    let playbackCtx = null;
    let playbackQueue = [];
    let isPlaying = false;
    let currentSource = null;
    let playbackGen = 0;
    let llmDone = false;

    // --- WebSocket ---

    function connect() {
        const proto = location.protocol === "https:" ? "wss" : "ws";
        ws = new WebSocket(`${proto}://${location.host}/ws`);
        ws.binaryType = "arraybuffer";

        ws.onopen = () => {
            statusDot.className = "dot connected";
            statusText.textContent = "已连接";
            addMessage("system", "已连接到 EVA");
        };

        ws.onclose = (event) => {
            statusDot.className = "dot disconnected";
            statusText.textContent = "已断开";
            addMessage("system", `连接断开(${event.code}${event.reason ? `, ${event.reason}` : ""})，3 秒后重连...`);
            stopRecording();
            setTimeout(connect, 3000);
        };

        ws.onerror = () => {
            statusText.textContent = "连接错误";
        };

        ws.onmessage = (event) => {
            if (typeof event.data === "string") {
                const msg = JSON.parse(event.data);
                handleMessage(msg);
            } else if (event.data instanceof ArrayBuffer) {
                handleTtsAudio(event.data);
            }
        };
    }

    function handleMessage(msg) {
        switch (msg.type) {
            case "hello":
                if (Array.isArray(msg.data.features) && msg.data.features.includes("wake_word")) {
                    wakeWordEnabled = true;
                    startRecording();
                }
                break;
            case "user_text":
                addMessage("user", msg.data.text);
                break;
            case "chunk":
                appendChunk(msg.data.text);
                break;
            case "done":
                finalizeStream(msg.data.text);
                break;
            case "error":
                addMessage("system", `错误: ${msg.data.message}`);
                break;
            case "interrupted":
                if (isPlaying) {
                    addMessage("system", "已打断");
                }
                stopPlayback();
                break;
            case "stt_partial":
                updateSttPartial(msg.data.text);
                break;
            case "stt_final":
                handleSttFinal(msg.data.text);
                break;
            case "voiceprint_accept":
                setVpStatus(true);
                break;
            case "voiceprint_reject":
                addMessage("system", "声纹验证未通过");
                setVpStatus(null);
                break;
        }
    }

    // --- 文字消息 ---

    function sendMessage() {
        const text = input.value.trim();
        if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;

        ws.send(JSON.stringify({ type: "chat", data: { text } }));
        input.value = "";
    }

    function addMessage(role, text) {
        removeSttPartial();

        const div = document.createElement("div");
        div.className = `message ${role}`;
        div.textContent = text;
        messagesEl.appendChild(div);
        messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    // --- STT 临时结果 ---

    let partialEl = null;

    function updateSttPartial(text) {
        if (!partialEl) {
            partialEl = document.createElement("div");
            partialEl.className = "message stt-partial";
            messagesEl.appendChild(partialEl);
        }
        partialEl.textContent = text;
        messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function removeSttPartial() {
        if (partialEl) {
            partialEl.remove();
            partialEl = null;
        }
    }

    function handleSttFinal(text) {
        removeSttPartial();
        if (text) {
            addMessage("user", text);
        }
    }

    // --- 流式回复 ---

    let streamEl = null;

    function appendChunk(text) {
        // D1: 仅在空闲或已是 EVA_BUSY 时进入 EVA_BUSY，录音中忽略过期 chunk
        if (micState === MicState.IDLE || micState === MicState.EVA_BUSY) {
            micState = MicState.EVA_BUSY;
        }

        if (!streamEl) {
            streamEl = document.createElement("div");
            streamEl.className = "message assistant";
            messagesEl.appendChild(streamEl);
        }
        streamEl.textContent += text;
        messagesEl.scrollTop = messagesEl.scrollHeight;
        llmDone = false;
    }

    function finalizeStream(fullText) {
        if (streamEl) {
            streamEl.textContent = fullText;
            streamEl = null;
        } else {
            addMessage("assistant", fullText);
        }
        llmDone = true;
    }

    // --- TTS 播放 ---

    function handleTtsAudio(arrayBuffer) {
        if (!playbackCtx) {
            playbackCtx = new AudioContext();
        }
        const gen = playbackGen;
        playbackCtx.decodeAudioData(arrayBuffer).then((audioBuffer) => {
            if (gen !== playbackGen) return;
            playbackQueue.push(audioBuffer);
            if (!isPlaying) playNext();
        }).catch((err) => {
            console.warn("TTS decode error:", err);
        });
    }

    function playNext() {
        if (playbackQueue.length === 0) {
            isPlaying = false;
            if (llmDone) {
                // B4: 记录 TTS 结束时间，添加尾音保护
                lastTtsEndTime = Date.now();
                if (micState === MicState.EVA_BUSY) {
                    micState = MicState.LISTENING;
                    if (audioCtx) statusText.textContent = wakeWordEnabled ? "等待唤醒中" : "聆听中";
                }
            }
            return;
        }
        isPlaying = true;
        const buffer = playbackQueue.shift();
        const source = playbackCtx.createBufferSource();
        source.buffer = buffer;
        source.connect(playbackCtx.destination);
        source.onended = () => {
            currentSource = null;
            playNext();
        };
        currentSource = source;
        source.start();
    }

    function stopPlayback() {
        playbackGen++;
        playbackQueue = [];
        isPlaying = false;
        llmDone = false;
        // 不再修改 micState——stopPlayback 只管理 TTS 状态
        // micState 由 playNext（TTS 自然播完）或 startRecording/stopRecording 管理
        if (currentSource) {
            try { currentSource.stop(); } catch (e) {}
            currentSource = null;
        }
    }

    // --- 麦克风录音 + 自适应能量检测 ---

    async function startRecording() {
        if (micState !== MicState.IDLE && micState !== MicState.EVA_BUSY) return;
        micState = MicState.LISTENING;
        micBtn.classList.add("recording");
        statusText.textContent = wakeWordEnabled ? "等待唤醒中" : "聆听中";

        stopPlayback();

        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    channelCount: 1,
                    echoCancellation: true,
                    noiseSuppression: true,
                },
            });

            audioCtx = new AudioContext({ sampleRate: 16000 });
            const source = audioCtx.createMediaStreamSource(mediaStream);
            const bufferSize = 1024;
            processor = audioCtx.createScriptProcessor(bufferSize, 1, 1);

            noiseSamples = [];
            preBuffer = [];
            energyThreshold = 0.02;
            noiseFloor = 0.005;

            processor.onaudioprocess = (e) => {
                if (!ws || ws.readyState !== WebSocket.OPEN) return;

                const float32 = e.inputBuffer.getChannelData(0);
                const pcm = float32ToInt16(float32);
                const energy = calcRMS(float32);

                if (micState === MicState.LISTENING) {
                    noiseSamples.push(energy);
                    if (noiseSamples.length >= 80) {
                        noiseFloor = noiseSamples.reduce((a, b) => a + b, 0) / noiseSamples.length;
                        energyThreshold = Math.max(noiseFloor * THRESHOLD_MULTIPLIER, 0.005);
                        noiseSamples = [];
                    }
                    preBuffer.push(pcm);
                    if (preBuffer.length > preBufferFrames) {
                        preBuffer.shift();
                    }
                }

                // EVA_BUSY 时仍然监听麦克风，用高阈值过滤 TTS 回声
                if (micState === MicState.EVA_BUSY) {
                    if (energy > 0.08) {
                        micState = MicState.USER_SPEAKING;
                        ws.send(JSON.stringify({ type: "speech_start" }));
                        clearTimeout(silenceTimer);
                        silenceTimer = setTimeout(onSilence, SILENCE_TIMEOUT_MS);
                        ws.send(pcm.buffer);
                    }
                    return;
                }

                const inTailGuard = (Date.now() - lastTtsEndTime) < TTS_TAIL_GUARD_MS;
                const effectiveThreshold = inTailGuard
                    ? energyThreshold * TAIL_GUARD_THRESHOLD_MULT
                    : energyThreshold;

                if (energy > effectiveThreshold) {
                    if (micState === MicState.LISTENING) {
                        micState = MicState.USER_SPEAKING;
                        ws.send(JSON.stringify({ type: "speech_start" }));
                        for (const buf of preBuffer) {
                            ws.send(buf.buffer);
                        }
                        preBuffer = [];
                    }
                    clearTimeout(silenceTimer);
                    silenceTimer = setTimeout(onSilence, SILENCE_TIMEOUT_MS);
                    ws.send(pcm.buffer);
                } else if (micState === MicState.USER_SPEAKING) {
                    ws.send(pcm.buffer);
                }
            };

            source.connect(processor);
            processor.connect(audioCtx.destination);
        } catch (err) {
            addMessage("system", `麦克风访问失败: ${err.message}`);
            stopRecording();
        }
    }

    function onSilence() {
        if (micState === MicState.USER_SPEAKING) {
            micState = MicState.LISTENING;
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: "speech_end" }));
            }
        }
    }

    function stopRecording() {
        if (micState === MicState.IDLE) return;

        clearTimeout(silenceTimer);
        silenceTimer = null;

        if (micState === MicState.USER_SPEAKING) {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: "speech_end" }));
            }
        }

        if (processor) {
            processor.disconnect();
            processor = null;
        }
        if (mediaStream) {
            mediaStream.getTracks().forEach((t) => t.stop());
            mediaStream = null;
        }
        if (audioCtx) {
            audioCtx.close();
            audioCtx = null;
        }

        noiseSamples = [];
        preBuffer = [];
        micState = MicState.IDLE;
        micBtn.classList.remove("recording");
        statusText.textContent = "已连接";
    }

    function toggleRecording() {
        if (micState === MicState.IDLE || micState === MicState.EVA_BUSY) {
            startRecording();
        } else {
            stopRecording();
        }
    }

    function calcRMS(float32Array) {
        let sum = 0;
        for (let i = 0; i < float32Array.length; i++) {
            sum += float32Array[i] * float32Array[i];
        }
        return Math.sqrt(sum / float32Array.length);
    }

    function float32ToInt16(float32Array) {
        const int16 = new Int16Array(float32Array.length);
        for (let i = 0; i < float32Array.length; i++) {
            const s = Math.max(-1, Math.min(1, float32Array[i]));
            int16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        return int16;
    }

    // --- 声纹注册与状态 ---

    const vpBtn = document.getElementById("vp-btn");
    let vpEnrolled = null; // null=未知, true=已注册, false=未注册

    async function checkVpStatus() {
        try {
            const resp = await fetch("/api/voiceprint/status");
            const data = await resp.json();
            vpEnrolled = data.configured ? data.enrolled : null;
            updateVpButton();
        } catch (e) {
            // voiceprint API 未就绪
        }
    }

    function setVpStatus(ok) {
        vpEnrolled = ok;
        updateVpButton();
    }

    function updateVpButton() {
        if (!vpBtn) return;
        if (vpEnrolled === null) {
            vpBtn.style.display = "none";
        } else if (vpEnrolled) {
            vpBtn.style.display = "";
            vpBtn.className = "vp-btn enrolled";
            vpBtn.title = "声纹已注册（点击重新注册）";
        } else {
            vpBtn.style.display = "";
            vpBtn.className = "vp-btn";
            vpBtn.title = "注册声纹";
        }
    }

    async function enrollVoiceprint() {
        if (micState !== MicState.IDLE) {
            addMessage("system", "请先停止录音再注册声纹");
            return;
        }

        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
            });
            const ctx = new AudioContext({ sampleRate: 16000 });
            const source = ctx.createMediaStreamSource(stream);
            const bufferSize = 1024;
            const proc = ctx.createScriptProcessor(bufferSize, 1, 1);
            const chunks = [];

            addMessage("system", "正在录制声纹（约 3 秒），请用正常音量说话...");
            vpBtn.classList.add("recording");

            proc.onaudioprocess = (e) => {
                const float32 = e.inputBuffer.getChannelData(0);
                const pcm = float32ToInt16(float32);
                chunks.push(new Int16Array(pcm));
            };

            source.connect(proc);
            proc.connect(ctx.destination);

            // 录制 3 秒
            await new Promise((resolve) => setTimeout(resolve, 3000));

            proc.disconnect();
            source.disconnect();
            stream.getTracks().forEach((t) => t.stop());
            ctx.close();
            vpBtn.classList.remove("recording");

            // 拼接并发送
            const totalLen = chunks.reduce((sum, c) => sum + c.length, 0);
            const merged = new Int16Array(totalLen);
            let offset = 0;
            for (const c of chunks) {
                merged.set(c, offset);
                offset += c.length;
            }

            const resp = await fetch("/api/voiceprint/enroll", {
                method: "POST",
                body: merged.buffer,
            });
            if (resp.ok) {
                vpEnrolled = true;
                updateVpButton();
                addMessage("system", "声纹注册成功");
            } else {
                const text = await resp.text();
                addMessage("system", `声纹注册失败: ${text}`);
            }
        } catch (err) {
            addMessage("system", `声纹注册出错: ${err.message}`);
            vpBtn.classList.remove("recording");
        }
    }

    // --- 事件绑定 ---

    sendBtn.addEventListener("click", sendMessage);
    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") sendMessage();
    });
    micBtn.addEventListener("click", toggleRecording);
    langSelect.addEventListener("change", () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "set_language", data: { language: langSelect.value } }));
        }
    });
    if (vpBtn) {
        vpBtn.addEventListener("click", enrollVoiceprint);
    }

    function toggleDebugMenu(force) {
        if (!debugMenu) return;
        debugMenu.hidden = typeof force === "boolean" ? !force : !debugMenu.hidden;
    }

    function openDebugLogs() {
        window.open("/admin/eva-core/debug", "_blank", "noopener,noreferrer");
        toggleDebugMenu(false);
    }

    // --- 事件绑定 ---

    sendBtn.addEventListener("click", sendMessage);
    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") sendMessage();
    });
    micBtn.addEventListener("click", toggleRecording);
    langSelect.addEventListener("change", () => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "set_language", data: { language: langSelect.value } }));
        }
    });
    if (vpBtn) {
        vpBtn.addEventListener("click", enrollVoiceprint);
    }
    if (debugBtn) {
        debugBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            toggleDebugMenu();
        });
    }
    if (debugLogsBtn) {
        debugLogsBtn.addEventListener("click", openDebugLogs);
    }
    document.addEventListener("click", (e) => {
        if (debugMenu && !debugMenu.hidden && !debugMenu.contains(e.target) && e.target !== debugBtn) {
            toggleDebugMenu(false);
        }
    });

    connect();
    checkVpStatus();
})();
