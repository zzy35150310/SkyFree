# 视频剪辑 Skill（video-editor）

SkyFree 通过 `skills/video-editor/SKILL.md` 学会剪辑视频，流程：
**技能发现 → 探测元数据 → DeepSeek 拆解多步流水线 → ffmpeg 执行 → 校验 → 汇报**。

## 目录

- `skills/video-editor/SKILL.md`：技能清单与给模型的指令（触发词、可用操作、输出约定、安全规则）
- `services/agent/skills/registry.py`：发现/匹配/加载 SKILL.md
- `services/agent/skills/video_edit.py`：核心 ffmpeg 操作（trim/concat/extract_audio/to_gif/compress/resize/add_subtitles/extract_frame/speed）
- `services/agent/skills/video_extra.py`：扩展操作（crop/rotate/flip/mute/add_music/volume）
- `services/agent/skills/video_pipeline.py`：LLM 多步规划 + 顺序执行 + 规则解析兜底
- `scripts/video_edit.py`：命令行入口

## 用法

在 SkyFree 里直接说：
- “把桌面最新的视频剪成前 5 秒”
- “把 demo.mp4 剪成前 2 秒，压缩后转成 GIF”
- “给 video.mp4 加字幕 subtitles.srt”
- “把 a.mp4 和 b.mp4 拼接起来”

命令行：
```bash
uv run python scripts/video_edit.py --task "把 /tmp/demo.mp4 剪成前 5 秒"
uv run python -m services.agent.general_runner --task "把 /tmp/demo.mp4 剪成前 2 秒并压缩"
```

MCP 工具（其他 AI 软件可用）：`video_info`、`video_edit`。

## 多步规划

`video_pipeline.execute_video_task_smart`：
1. 读取 `SKILL.md` 作为系统提示；
2. 调用 DeepSeek 输出 `{"summary", "steps": [{op, params}]}`；
3. 校验 op 白名单与参数；后一步默认接续前一步输出；
4. 执行失败或模型不可用时自动回退到规则解析（`parse_video_task`）。
