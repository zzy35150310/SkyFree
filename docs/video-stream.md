# 连续视频流小模型预处理（runtime/video_stream.py）

> **v2 起默认不再使用本文的常驻连续视频流**：`general_runner` 默认改用「按需 FIM」（`runtime/fim_ondemand.py`）——
> 不常驻、无后台线程、不额外截屏；只在每次观察时拿已经截好的那张图跟上一张做一次很小的差分，
> 有变化才裁 128×128 小片跑一次模型（没变化不推理、模型首次需要才加载）。
> 本文的 `ContinuousVideoStream` 仍保留，需要时用 `--video-stream` 显式开启（长时间常驻 2fps 截屏+推理会比较吃 CPU）。

大模型不直接看视频。本地小模型层在后台持续采样屏幕，把最近几秒压缩成「时间线文本 + 抽帧条图片」再喂给大模型。

## 流水线

```
thunder-agentd ScreenCaptureKit (jpeg)
      │  后台线程，默认 2fps
      ▼
ContinuousVideoStream
  ├─ 缩略图 160px 宽
  ├─ runtime.diff：dHash + 16×9 网格 MSE → 变化 tile / 区域
  ├─ LocalIntentTagger：idle / typing / click / scroll / appear / text_change / scene_change / loading
  │    （可注入本地 FIM 预测器：predictor.predict(thumb)["intent"]）
  └─ 环形缓冲 window_s=6s
      │  digest(strip_path=...)
      ├─ summary：  最近 5.2s 连续视频（本地小模型 2.0fps 采样 10 帧，检测到 3 次变化）；t=-3.1s click 变化2% 区域:右上；…；距上次变化 0.4s，当前意图=click
      └─ strip PNG：最多 6 帧联络表（旧→新），每格标注 t=-3.1s click
```

## 接入位置

- `RealObserver(video=stream)`：每次 observe 顺带生成 digest，`Observation.video / video_strip_path` 写入事件日志。
- `DeepSeekPlanner.plan()`：prompt 里带 `video_timeline` / `video_timeline_events`；图片顺序为「抽帧条 → 当前截图」。
- `general_runner` 默认开启：`--no-video` 关闭，`--video-fps` / `--video-window` 调参，启动后有 ~1s 预热攒帧。

## 测试

```bash
.venv/bin/python -m pytest runtime/tests/test_video_stream.py
```
