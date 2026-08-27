# English2Meaning 项目路由

## 事实优先

- 当前仓库的代码、实际运行产物、测试结果和 Git 状态是项目事实的第一证据。
- 项目记忆用于解释稳定背景，不能替代当前实现或运行结果；发现冲突时报告并以当前事实为准。

## 开始任务

非平凡任务先读取：

1. 当前仓库的 `README.md`、`pyproject.toml` 和 Git 状态；
2. `/Users/alan/Obsidian/Codex/Index.md`；
3. `/Users/alan/Obsidian/Codex/English2Meaning/index.md`；
4. 按需读取同目录的 `context.md`、`decisions.md`；`log.md` 仅在需要历史记录或失败模式时读取；
5. 再核对相关代码、测试和必要的本地运行结果。

只有任务涉及知识库内容或 Source 规则时，才按
`Home → Map → Concept → Source` 检索 Obsidian；不要无目的扫描保管库。全局 Codex Memory 只能辅助召回，不能覆盖上述事实、项目决策或可验证证据。

## 产物与写回

- E2M 负责来源获取、ASR、faithful reading article 和 Obsidian Source mirror，不自动创建 Concept、Map 或 Project。
- Source fidelity 优先：保留来源观点、例子、限定条件和顺序；不得用外部知识补写或把文章改成摘要。
- `runs/` 是运行证据和缓存；不要提交音频、原始 metadata、临时产物或凭据。
- 如需把长期项目事实、决策或陷阱写入项目记忆，先向用户展示拟写摘要并取得确认；不写入聊天流水、临时命令、cookies、token 或无复用价值的日志。

## 协作与验证

- 复杂架构/企划优先使用 GPT-5.6 Sol 的中高推理强度，执行优先使用 GPT-5.6 Luna max；这是协作偏好，不是能力保证。
- 只做与目标相关的最小充分验证；不做繁琐全库测试或随机外部 E2E。修改前确认范围，保持可回滚，并报告实际读取与验证结果。
