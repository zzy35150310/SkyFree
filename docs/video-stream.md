# 连续视频流小模型预处理（runtime/video_stream.py）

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
