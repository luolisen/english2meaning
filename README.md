# English2Meaning

一个控制复杂度的本地视频理解链路，支持本地文件和 yt-dlp 可处理的 URL：

```text
Local file / URL
      -> source metadata + local media
      -> ffmpeg 音频 -> MLX Whisper 带时间戳 transcript
      -> local LLM visual-points JSON -> ffmpeg 定点截图
      -> faithful reading article.md + transcript + frames
      -> copy article.md to $HOME/Obsidian/Sources/E2M
```

最终运行时只保留一个 ASR：`mlx-community/whisper-large-v3-turbo`。
没有加入 VAD、speaker diarization、OCR、scene detection、frame dedup 或独立视觉模型。

## 当前实测环境

- macOS 26.6.2 / Apple Silicon arm64 / 16 GB RAM
- Python 3.12.14（`uv` 创建）
- Homebrew `ffmpeg 9.0.1` / `ffprobe 9.0.1`
- `yt-dlp 2026.08.19`
- `mlx-whisper 0.4.3` / `mlx-lm 0.31.3` / `mlx 0.32.1`
- PyTorch MPS 可用；最终运行脚本不依赖 PyTorch API

## 安装

```bash
brew install ffmpeg
python3 -m pip install --user -U yt-dlp
uv venv --python 3.12 /Users/alan/English2Meaning/.venv
uv pip install --python /Users/alan/English2Meaning/.venv/bin/python -r /Users/alan/English2Meaning/requirements.txt
uv pip install --python /Users/alan/English2Meaning/.venv/bin/python --no-deps -e /Users/alan/English2Meaning
```

首次运行会从 Hugging Face 下载 `mlx-community/whisper-large-v3-turbo`，权重约 1.61 GB；之后复用本机 Hugging Face 缓存。URL 模式还需要可执行的 `yt-dlp`、`ffmpeg` 和 `ffprobe`。

## CLI Entry

安装 editable package 后，先把虚拟环境加入当前终端的 `PATH`：

```bash
export PATH="/Users/alan/English2Meaning/.venv/bin:$PATH"
e2m
```

`e2m` 会直接进入交互式 English2Meaning Home 页面，不会在启动时要求输入文本路径。按 `Enter` 或 `O` 调用 macOS 原生文件选择器，也可以启动时传入视频：

```bash
e2m /path/to/input-video.mp4
e2m "https://www.youtube.com/watch?v=..."
e2m --knowledge exclude
```

没有 `--knowledge` 时，TUI 在来源确认后询问；显式传入时应用于当前任务。URL 也可以在 Home 按 `[U]` 输入。

原来的独立脚本方式仍然可用：

```bash
/Users/alan/English2Meaning/.venv/bin/python /Users/alan/English2Meaning/tui.py
```

## 自动运行

本地视频和 URL 使用同一个后续 pipeline。`--knowledge` 显式决定这份 Source 是否加入知识库；选择加入只表示以后可以整理成概念或主题导航，不会立即自动生成这些内容。

本地视频：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/pipeline.py \
  /path/to/input-video.mp4 \
  --output /Users/alan/English2Meaning/runs/my-video \
  --knowledge exclude
```

URL：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/pipeline.py \
  "https://www.youtube.com/watch?v=..." \
  --knowledge include
```

没有传 `--knowledge` 时，交互式终端会询问 `Y/N/C`；非交互运行安全默认为 `exclude` 并在 stdout 记录。`C` 在任何 prerequisite、yt-dlp、ffmpeg、Whisper 或 LLM 启动前结束任务。

URL 模式固定禁用 playlist，下载包含 video/audio stream 的媒体，默认使用不超过 1080p 的视频+音频选择并合并为适合 ffmpeg/ffprobe 的媒体。不会静默降级为 audio-only，也不会绕过登录、地区、风控、付费或平台权限。

默认 selector 实际使用：

- 模型：`mlx-community/Qwen3-4B-Instruct-2507-4bit`
- runtime：`mlx-lm 0.31.3`
- 本机模型目录占用约 2.1G；Hub 权重文件元数据为 2,263,022,417 bytes
- 输出仍是当前既有 points 契约，不增加字段：

```json
[
  {"time_s": 72.84, "reason": "API diagram is likely visible.", "confidence": 0.9}
]
```

selector 会把通过校验的结果写成 `visual-points.json`，然后默认每个点截取 `-2s / 0s / +2s` 三张截图。

## 调试和缓存

只做音频、ASR、transcript 和 prompt，不运行 selector：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/pipeline.py /path/to/input-video.mp4 \
  --output /Users/alan/English2Meaning/runs/my-video \
  --asr-only
```

只复用已有 transcript 重新跑 selector，不重新跑 Whisper：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/pipeline.py /path/to/input-video.mp4 \
  --output /Users/alan/English2Meaning/runs/my-video \
  --selector-only --force
```

只用手工或外部 LLM 返回的既有 points JSON 截帧，保留原有两阶段兼容路径：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/pipeline.py \
  /path/to/input-video.mp4 \
  --output /Users/alan/English2Meaning/runs/my-video \
  --points /path/to/visual-points.json \
  --force
```

只复用已有 transcript 和 points 截帧，不运行 ASR：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/pipeline.py /path/to/input-video.mp4 \
  --output /Users/alan/English2Meaning/runs/my-video \
  --points /path/to/visual-points.json \
  --frames-only --force
```

`--force` 只在 source kind、URL/source ID、下载媒体 fingerprint 或本地文件 fingerprint、ASR model、language、transcript schema、segments contract 和 16 kHz mono PCM WAV 全部匹配时复用。不会仅因为 `transcript.json` 存在就复用；selector 还会校验 points schema、模型、语言和 transcript 摘要，article 还会校验 source、模型、语言、transcript 摘要和正文 hash。knowledge 变化只重写确定性的 frontmatter，不重新调用 article LLM。

`--no-selector` / `--asr-only` 只生成音频、transcript 和 prompt；`--asr-only` 会保留 knowledge 到 `metadata.json`，但不生成 article，也不执行 Obsidian mirror。

## Faithful Reading Article

完整运行会使用已经部署的 `mlx-community/Qwen3-4B-Instruct-2507-4bit`，通过现有 `mlx-lm` runtime 从 transcript 生成 `article.md`。它是 faithful reading article，不是 summary、翻译或知识笔记：优先保留原信息、词汇、例子、类比和解释顺序，只整理口语结构、去掉 filler，并修复明显的 ASR 断句；`source fidelity > writing quality`。

也可以单独对已有 transcript 生成文章，不重新运行 Whisper：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  /Users/alan/English2Meaning/article_generator.py \
  /Users/alan/English2Meaning/runs/my-video/transcript.json \
  --output /Users/alan/English2Meaning/runs/my-video/article.md \
  --force
```

## TUI v2 日常入口

TUI 使用 Python 3.12 自带的 `curses`，不增加 TUI framework 依赖。普通用户不需要配置 output directory；仍可通过 CLI 的 `--output` 指定输出目录。

Home 页面：

- `[Enter]` 或 `[O]`：通过 `osascript` 打开 macOS 原生文件选择器
- `[U]`：输入 `http/https` 视频 URL
- `[Q]`：退出

选择本地视频或 URL 后，按 Enter 会先显示知识库候选选择：

- `[Y]`：`knowledge: include`
- `[N]`：`knowledge: exclude`
- `[C]`：取消当前任务，不启动处理进程

选择来源后：

- `[Enter]`：确认并运行 pipeline
- `[C]`：重新选择视频
- `[Q]`：返回 Home

完成后：

- `[A]`：查看 `article.md`
- `[T]`：查看 `transcript.txt`
- `[I]`：用 Finder 打开 `frames/`
- `[O]`：用 Finder 打开 run output
- `[N]`：选择并处理下一个本地视频
- `[U]`：输入并处理下一个 URL
- `[D]`：查看内部 debug 文件和原始日志
- `[Q]`：退出

运行过程中主界面只显示 Source Metadata、Video Download、Audio、Whisper ASR、Transcript、Visual Selection、Article、Frames 和 Obsidian 的 `✓/●/○` 状态；pipeline 原始 stdout、yt-dlp 日志和内部 JSON 只保留在 Details 中。完成页显示 Knowledge、article、transcript、visual points、frames 和实际 mirror 路径。`Q` 会请求停止当前 pipeline 进程组及其 ffmpeg/yt-dlp 子进程。

文件选择器不限制扩展名；实际能否处理由 `ffprobe` 和 `ffmpeg` 对 container/codecs 的读取能力决定。

## 输出

### User Outputs

日常使用只需要以下三个产物：

- `article.md`：忠实整理后的英文阅读文章，不是总结或翻译
- `transcript.txt`：带时间段的英文 transcript
- `frames/`：visual points 附近的 JPG 截图

完成完整 pipeline 后，`article.md` 还会被复制到默认目录 `$HOME/Obsidian/Sources/E2M`。run output 中的原始 `article.md` 始终保留。

### Internal Outputs

以下文件用于缓存、调试和交给多模态模型，不是日常阅读入口：

- `audio-16khz-mono.wav`：ffmpeg 抽出的 ASR 输入
- `metadata.json`：source contract、真实 yt-dlp metadata、媒体信息、knowledge 和阶段状态
- `transcript.json`：`segments[].start/end/text` 与 `segments[].words[].start/end`
- `visual-points.json`：local selector 返回并通过校验的 points
- `selector.json`：实际模型、runtime、耗时和点数
- `frames.json`：每个点、偏移、实际截取时间和文件路径
- `visual_selection_prompt.md`：selector contract；时间戳使用数值秒
- `analysis_bundle.md`：当前输出文件清单和截图索引
- `*.stdout.log` / `*.stderr.log`：metadata、下载、probe、音频和截图命令日志
- `error.json`：失败阶段和简明原因；失败 run 不删除中间证据

## Obsidian mirror

镜像只做文件复制，不重新调用 LLM，也不修改 article 内容。目标文件名优先取 URL 的真实 yt-dlp title，本地文件取 stem：

```text
How OAuth Works.mkv
→ $HOME/Obsidian/Sources/E2M/How OAuth Works.md
```

目录优先级为：

```text
--obsidian-dir > E2M_OBSIDIAN_DIR > $HOME/Obsidian/Sources/E2M
```

如果目标已存在，会依次使用 ` (2)`, ` (3)` 等后缀，绝不静默覆盖。Obsidian 是 secondary output：复制失败时会显示精确错误，但 article、transcript、frames 等核心 pipeline 仍可成功完成。

## Source frontmatter

article 正文先由现有 Faithful Reading Article generator 生成；完成 visual/article 流程后，再由真实 source metadata 确定性添加 YAML。`knowledge` 和 `status` 是独立字段：

```yaml
---
title: "真实标题"
type: source
collection: E2M
source_type: video
platform: "youtube"
source: "https://..."
source_id: "真实 ID"
author:
  - "真实作者"
published: 2026-08-25
created: 2026-08-25
language: en
knowledge: include
status: raw
topics: []
tags:
  - source
  - source/e2m
---
```

本地来源没有可靠 URL、ID、作者或平台时省略这些字段；绝不把本地绝对路径、cookie、request headers 或完整未过滤 metadata 写进 frontmatter。E2M producer 使用真实来源标题作为 `title`；文件名安全处理不改变标题语义，也不自动写入 `source_title`。只有知识库维护 Agent 经用户确认进行语义重命名时，才用 `source_title` 保存原始标题。E2M 只写 `status: raw`，不创建 Concept、主题导航、Wiki 链接，也不自动写 `[[内部链接]]`。历史笔记没有 `knowledge` 字段时不自动推断、不修改。

## URL acquisition、失败和 run

URL run 目录名来自 yt-dlp 返回的真实 title 和 ID，并经过安全文件名处理：

```text
runs/
└── Video Title-VIDEO_ID/
    ├── metadata.json
    ├── downloaded-video.*
    ├── audio-16khz-mono.wav
    ├── transcript.json
    ├── transcript.txt
    ├── visual-points.json
    ├── selector.json
    ├── article.md
    ├── frames.json
    ├── frames/
    ├── analysis_bundle.md
    └── *.stdout.log / *.stderr.log
```

`metadata.json` 只作为 run 内部证据保存真实 yt-dlp metadata 和 source contract；Obsidian frontmatter 只使用确定性的来源字段。阶段失败会记录为 Source Metadata、Video Download、Audio、Whisper ASR、Transcript、Visual Selection、Article、Frames 或 Obsidian。metadata 已取得但下载失败时保留 run、metadata 和原始日志；mirror 失败只产生 warning。

E2M 不按扩展名白名单限制 URL 或本地输入；是否可处理取决于当前 `ffprobe` 是否识别到有效 video/audio stream，以及 `ffmpeg` 是否能完成 16 kHz mono WAV 抽取。

## MKV 实测

E2M 不按扩展名限制输入；输入兼容性取决于当前 `ffmpeg` 是否能够读取对应 container/codecs。MKV 已使用当前环境中用户 Downloads 的实际文件完成测试：

`/Users/alan/Downloads/What is liquidity？.mkv`

`ffprobe` 实际返回：

- container：`matroska,webm`
- duration：`95.061s`
- video：H.264 High，1920×1080
- audio：Opus，48 kHz，2 channels

pipeline 成功完成 ffmpeg 音频抽取、Whisper、visual selector、article 和截帧；抽出的 ASR 音频为 PCM s16le、16 kHz、单声道。该样本 selector 返回 0 visual points，因此 frames 数量为 0，这是合法结果。第二次完整运行生成了 `What is liquidity？ (2).md`，验证了同名冲突处理。

## A/B 实测记录

测试视频：YouTube `What is an API? (in 3 minutes)`，yt-dlp 元数据确认时长 205 秒；下载后的 MP4 由 ffprobe 确认时长 204.594 秒、854×480、H.264 + Opus。抽音频后为 204.593 秒、16 kHz、单声道 PCM WAV。

| 方案 | 输入 | 时间 | 结果 |
|---|---:|---:|---|
| Whisper large-v3-turbo / MLX | 204.593 s | 约 16 s | 44 segments；返回原生 segment/word timestamps；3,615 文本字符 |
| Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B | 204.593 s | 232.29 s | 607 word timestamps；3,462 文本字符；需两套权重 |

Qwen 初次使用 `max_new_tokens=512` 时出现中后段截断；按官方长音频提示提高到 2,048 后文本恢复完整，但速度和部署复杂度仍明显高于 Whisper。因此最终构建不保留 Qwen 运行时，仅保留 A/B 结果 JSON 作为记录。

## 已验证的端到端输出

`runs/e2e-api/` 是 baseline 的手工 points fixture 样例，包含 3 个点和 9 张截图。

`runs/phase2-api/` 是接入 local selector 后的自动样例：同一 204.594 秒 API 视频得到 44 个 transcript segments、5 个 points 和 15 张截图；points 均通过既有 `time_s/reason/confidence` 校验。

本地 selector 的当前 warm-run 记录：模型加载约 1.6–2.8 秒，生成约 14.0–20.4 秒，单次 selector 约 18.3–25.9 秒；完整 warm pipeline 的 `/usr/bin/time -l` 最大常驻内存约 2.86–3.49 GB，第一次下载样本的峰值为 4.19 GB。第一次下载不计入上述日常推理时间。

## Article 三视频验证

使用已有的三条本地测试视频，并通过 `--force` 复用已验证的 Whisper transcript；selector 和 article 均实际重新运行。以下是最终输出中的可读结果：

| 视频 | transcript | visual points / frames | article | 检查结果 |
|---|---:|---:|---:|---|
| `job-interview.mp4` | 91 segments | 0 / 0 | 2,694 chars，8 段 | 保留完整问答、人物、学历、工作经历、薪资和福利；没有新增事实 |
| `oidc-flow.mp4` | 84 segments | 6 / 18 | 2,489 chars，5 段 | 保留 Okta、OIDC、Postman、MFA、token、session cookie 和签名信息；没有发现文章额外编造 |
| `api-in-3-minutes.mp4` | 44 segments | 5 / 15 | 3,603 chars，8 段 | 保留 waiter analogy、航空订票 API 请求/响应流程和 MuleSoft；没有发现额外编造 |

三条文章都没有出现总结式改写或明显词汇升级。已知限制是 article generator 忠实继承 transcript 的 ASR 错误，例如 OIDC 视频中的 `GWT analyzer`、API 视频中的 `software options`；它不会擅自用外部知识改正这些词。

## Deterministic tests

不下载真实 URL、不加载大模型即可运行 source/acquisition/cache/frontmatter/TUI 和本地 media smoke tests：

```bash
/Users/alan/English2Meaning/.venv/bin/python \
  -m unittest discover -s /Users/alan/English2Meaning/tests -v
```

真实 URL 下载和模型 E2E 需要用户提供测试 URL 并明确允许执行；当前测试使用 fake yt-dlp 和本地合成视频，不伪造网络结果。

在本机的三次集成运行中，Whisper 均由已有缓存复用；selector + article + 截帧总耗时约 31.65–35.33 秒，selector 约 13.33–15.05 秒，article 约 14.99–19.16 秒，最大常驻内存约 2.86 GB。完整首次下载模型的峰值不计入日常运行时间。

## Selector 小规模 A/B

| 模型 | 实际权重文件 | 观察 | 决策 |
|---|---:|---|---|
| `mlx-community/Qwen3-1.7B-4bit` | 968,080,210 bytes | 有截断、重复点和视觉召回不稳定 | 淘汰 |
| `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | 868,628,559 bytes | 出现 fenced/非法 JSON 和普通叙述误选 | 淘汰 |
| `mlx-community/Qwen2.5-3B-Instruct-4bit` | 1,736,293,090 bytes | 有一次返回 `start_s/end_s`，偏离既有 `time_s` 契约 | 淘汰 |
| `mlx-community/Qwen3-4B-Instruct-2507-4bit` | 2,263,022,417 bytes | 当前 prompt 下返回合法既有契约；API 样本 5 点、OIDC 样本 6 点、普通 interview 0 点 | 保留 |

本地测试视频、音频、模型缓存和 `runs/` 生成物只用于验证，baseline 提交中不包含这些文件；它们仍保留在本机的 `/Users/alan/English2Meaning` 目录。
