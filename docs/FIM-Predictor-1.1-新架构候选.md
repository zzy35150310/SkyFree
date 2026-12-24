# FIM Predictor 1.1 新架构候选（待确认，不直接改训练链路）

## 1. 为什么可以换架构

当前 100K–500K 模型仍沿用阶段 4 的 `FrameEncoder → GRU → Fusion` 结构：

- 3 层普通卷积 + `AdaptiveAvgPool2d(1)` 把每帧压成单一通道向量，空间布局（按钮位置、窗口边缘、指针相对关系）容易丢失；
- 时序侧只有单层 GRU，长期依赖和跨帧对齐能力有限；
- 运动信息依赖手工构造的 46 维帧差特征，虽然阶段 2 证明有效，但表达仍受限；
- 容量扩大后参数量上去了，但 10 轮 synthetic val 提升还不稳定（250K `joint_acc=0.265`，500K `0.320`），需要比较“更合适的结构”而不只是加宽旧 CNN。

## 2. 候选架构

### 方案 A：Depthwise ConvNeXt + Temporal Attention（推荐）

- 帧编码器：4×4 patch stem + 2 个 depthwise-separable residual block（7×7 depthwise + 1×1 pointwise），保留 `4×4` 空间 token，而不是立刻全局平均池化。
- 时序：8 帧 token 做可学习位置编码，接 2 层轻量 temporal attention（或 token-mixing MLP），再用 attention pooling 汇合到当前时刻。
- 运动分支：保留现有 46 维运动特征，经 gated MLP 注入融合层；时间头仍直接接收运动嵌入。
- 目标规模：250K（Pro）与 500K（Ultra）两档；输入/输出契约不变（8×64×64、dt、48 维 ui_state）。
- 优点：比纯 Transformer 更省数据，空间结构保留更好，ONNX 算子成熟，适合 8GB 本机 MPS 训练。
- 风险：depthwise 卷积在 MPS/ONNX 上的兼容与延迟需重新实测。

### 方案 B：Tiny Video Transformer

- 8×8 patch（64 token/帧 × 8 帧）+ 4 层 4 头时空 attention，参数量 250K–1M。
- 优点：全局关系建模强；缺点：对真实标注量要求高，当前真实人工标注为 0，容易过拟合合成数据；ONNX 与边缘延迟风险更高。

### 方案 C：Dual-stream CNN + 显式运动流

- 主视觉流走 CNN，另一路走帧差/光流图，双流融合后接 GRU。
- 优点：对指针、滚动、弹窗位移敏感；缺点：手工特征更重、延迟和参数量不易压到 250K，且工程复杂度最高。

## 3. 推荐路线

优先做 **方案 A：Depthwise ConvNeXt + Temporal Attention + Motion Branch**，先只落地 250K Pro 一档作为实验变体，与现有 `motion_250k` 在完全相同的 synthetic 10 轮配置下对比：

1. 参数量控制在 230K–270K；
2. 输出键与 shape 完全不变；
3. batch=1 CPU/ONNX 中位延迟不超过现有 250K 的 1.5 倍（当前 ONNX 中位 `1.98ms`）；
4. 先不替换运行时默认，先跑单测 + 10 轮 synthetic 筛选；
5. 若 250K 有收益，再扩 500K Ultra；否则回到数据/标签问题。

## 4. 待确认

- 是否同意采用方案 A 作为下一阶段实验架构；
- 是否保留 `motion` 手工运动分支（推荐保留）；
- 新架构训练是否也先只用 CPU，还是同步加入 MPS 训练开关。