# SuperMimic 机械臂操作（KUKA iiwa 7）

[English](README.md) · 简体中文

在 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo Warp）中为 **KUKA LBR iiwa 7 + Robotiq 2F-85** 训练 20 Hz 低维状态策略，无需图像输入。
[SuperMimic](https://arxiv.org/abs/2610.28480) 从仿真数据学习可微世界模型，复位课程借鉴 [OmniReset](https://arxiv.org/abs/2603.15789)，由 CLab 的 15 个任务脚本专家提供起点。已有 12 个任务通过原生 FP64 关节阻抗控制评估。

> 早期 ARX 实现保留在 `main` 分支，合并后可查阅合并前的版本历史。

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/media/box_in_bin.gif" width="100%" alt="把红盒放入黄筐"><br><code>box_in_bin</code></td>
    <td align="center" width="33%"><img src="docs/media/banana.gif" width="100%" alt="把香蕉放上红盘"><br><code>banana</code></td>
    <td align="center" width="33%"><img src="docs/media/knob_turn.gif" width="100%" alt="旋转旋钮，使红标朝向机械臂"><br><code>knob_turn</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/shelf_place.gif" width="100%" alt="把蓝碗放到木箱顶上"><br><code>shelf_place</code></td>
    <td align="center" width="33%"><img src="docs/media/door_open.gif" width="100%" alt="打开玩具微波炉门"><br><code>door_open</code></td>
    <td align="center" width="33%"><img src="docs/media/tee_place.gif" width="100%" alt="把红色 T 形块放入对应轮廓"><br><code>tee_place</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/hook_pull.gif" width="100%" alt="用钩子将紫色方块从拱门下拉出"><br><code>hook_pull</code></td>
    <td align="center" width="33%"><img src="docs/media/square.gif" width="100%" alt="把绿色方螺母套上红柱"><br><code>square</code></td>
    <td align="center" width="33%"><img src="docs/media/mug_hang.gif" width="100%" alt="把红杯挂上木制杯架"><br><code>mug_hang</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/gear_mesh.gif" width="100%" alt="把绿齿轮套上轴并与紫齿轮啮合"><br><code>gear_mesh</code></td>
    <td align="center" width="33%"><img src="docs/media/drawer.gif" width="100%" alt="把绿色胶囊放入打开的抽屉并推闭抽屉"><br><code>drawer</code></td>
    <td align="center" width="33%"><img src="docs/media/cup_stack.gif" width="100%" alt="先把红杯套入绿杯，再把棕杯套入红杯"><br><code>cup_stack</code></td>
  </tr>
</table>

每段 GIF 选取 3 个完整的确定性 `full_task` 成功回合，以 2 倍速播放。每次从固定初始关节位姿出发，布局种子各不相同。所示 36 个回合均无硬停，画面仅用于展示。

## 原生 FP64 硬停评估

各行对应上方演示的导出策略。**留出集**汇总在线生成的初始位姿起点（T0，即 `full_task`）与专家复位起点。**CLab** 用相同的 100 个初始种子分别测试标准时限和双倍时限。硬停次数按留出集 / 1× / 2× 排列，非有限值统计覆盖三组。

| 任务 | 轮次 | 留出集 | `full_task` | CLab 1× | CLab 2× | 硬停 | 非有限值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `box_in_bin` | 8000 | 99.61% (1275/1280) | 100.00% | 99% | 99% | 0 / 1 / 1 | 0 |
| `banana` | 8000 | 99.84% (1278/1280) | 99.22% | 100% | 100% | 2 / 0 / 0 | 0 |
| `knob_turn` | 6000 | 99.69% (1276/1280) | 100.00% | 100% | 100% | 4 / 0 / 0 | 0 |
| `shelf_place` | 3051 | 99.53% (1274/1280) | 99.22% | 99% | 99% | 2 / 1 / 1 | 0 |
| `door_open` | 6000 | 99.69% (1276/1280) | 99.61% | 100% | 100% | 4 / 0 / 0 | 0 |
| `tee_place` | 4000 | 100.00% (1792/1792) | 100.00% | 100% | 100% | 0 / 0 / 0 | 0 |
| `hook_pull` | 6000 | 99.88% (799/800) | 100.00% | 99% | 100% | 0 / 1 / 0 | 0 |
| `square` | 6000 | 95.31% (1464/1536) | 94.53% | 93% | 95% | 1 / 0 / 0 | 0 |
| `mug_hang` | 8000 | 96.42% (1481/1536) | 93.75% | 93% | 96% | 35 / 4 / 3 | 0 |
| `gear_mesh` | 8000 | 99.86% (699/700) | 99.00% | 98% | 98% | 0 / 0 / 0 | 0 |
| `drawer` | 6000 | 93.38% (747/800) | 89.00% | 87% | 90% | 5 / 0 / 1 | 0 |
| `cup_stack` | 6000 | 97.88% (1664/1700) | 91.00% | 87% | 91% | 0 / 0 / 0 | 0 |

各次评估的复位库覆盖范围不同。`cup_stack` 主表使用 16 个库内类别加 T0。同一策略在旧版 8 类库加 T0 上为 870/900（96.67%），T0 为 88%，CLab 为 88% / 90%。跨库比较时应优先看初始位姿出发的结果。

### 控制延迟

另一次 `knob_turn` 训练用 `--control-latency 0,1` 逐回合随机采样延迟，评估时分别固定为 0 步和 1 步。

| 延迟 | 轮次 | 留出集 | `full_task` | CLab 1× | CLab 2× | 硬停 | 非有限值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 ms | 6000 | 99.00% (495/500) | 98.00% | 99% | 99% | 5 / 1 / 1 | 0 |
| 50 ms | 6000 | 99.20% (496/500) | 97.00% | 100% | 100% | 4 / 0 / 0 | 0 |

### 尚未毕业的多物体长时序任务

`color_sort`、`sweep` 和 `shape_sorter` 需要分轮操作 3 至 4 个物体，时限分别为 900、920 和 1600 个策略步。物理环境、脚本专家、高密度复位库、离线测试和阶段性训练均已落地，尚未达到整任务毕业门槛。后续计划用统一的逆向课程消除对手工想象奖励的依赖。

## 方法

1. **原生仿真。** [CLab 核心](src/clab/VENDORED.md) 提供物理环境与成功判据。仿真回合从测量状态计算奖励。采集用 FP32 阻抗控制并记录停机事件，评估用 FP64，触发硬停即结束对应回合。可微奖励近似只用于 `rl/` 下的想象轨迹。
2. **专家复位。** 沿脚本专家轨迹采集中间状态，用原生动力学验证后入库。将这些状态与 T0 混合采样，策略在学会稳定接近物体之前就能练习释放。
3. **可微推演。** 单个五隐层 MLP 预测动力学，结合可微前向运动学做 16 步时间反向传播。展示检查点的世界模型为 452–484 万参数，Actor 为 328–356 万，计入 Critic 后每套仍少于 900 万。

## 安装与运行

在 Linux 仓库根目录用 uv 创建项目指定的 Python 3.13 环境。下列检查使用 CPU，后续仿真和训练示例需要 CUDA 环境。

```bash
uv sync --extra dev
uv run clab tasks
uv run ruff check src tests && uv run pytest -m "not gpu"
```

### 专家与复位库

先运行四种布局，再为两个示例分别采集训练库和留出库。采集数量按库内类别计算。

```bash
uv run clab expert box_in_bin --seeds 0 3 --num-envs 4
for task in box_in_bin knob_turn; do
  mkdir -p "banks/$task"
  uv run clab resets collect --task "$task" --per-category 4000 \
    --out "banks/$task/train.pt"
  uv run clab resets collect --task "$task" --per-category 256 \
    --seed-start 1000000 --out "banks/$task/held_out.pt"
done
```

### Plan B 训练与原生评估

以下 Bash 示例使用紧凑世界模型和混合优化器。请按顺序执行，并使用新的输出目录。上表来自归档训练及其原始复位库，重新采集的结果可能不同。

```bash
plan_b=(--wm-hidden 1024,1024,1024,1024,1024 --optimizer hybrid
        --wm-batch-size 2048 --policy-batch-size 4096 --async-overlap full
        --world-model-only-iterations 1000 --world-model-epochs 4
        --action-noise 0.1 --action-noise-after-model-phase 0.1)
uv run clab train supermimic "${plan_b[@]}" --task box_in_bin \
  --num-envs 4096 --iterations 8000 --reset-bank banks/box_in_bin/train.pt \
  --output runs/box
uv run clab eval policy --task box_in_bin --checkpoint runs/box/model_008000.pt \
  --bank banks/box_in_bin/held_out.pt --episodes-per-category 256 \
  --clab-seeds 100 --output runs/box/eval/model_008000.json
```

在同一终端中训练随机延迟策略，再分别评估两种固定延迟。

```bash
uv run clab train supermimic "${plan_b[@]}" --task knob_turn \
  --num-envs 2048 --iterations 6000 --reset-bank banks/knob_turn/train.pt \
  --control-latency 0,1 --stagger-resets --exploration-fraction 0.1 \
  --exploration-steps 16 --reset-start-fraction 0.25 --output runs/knob
for delay in 0 1; do
  uv run clab eval policy --task knob_turn --checkpoint runs/knob/model_006000.pt \
    --bank banks/knob_turn/held_out.pt --episodes-per-category 100 \
    --clab-seeds 100 --control-latency "$delay" \
    --output "runs/knob/eval/model_006000_lat${delay}.json"
done
```

## 任务规格

Actor 与 Critic 列为输入维数。库内类别数取自当前采集器的 `categories_for`，不含 T0。历史评估可能使用早期复位库。

| 任务 | 目标 | 时限（秒） | Actor | Critic | 库内类别 | 状态 |
|---|---|---:|---:|---:|---:|---|
| `box_in_bin` | 把红盒放入黄筐 | 20 | 255 | 505 | 5 | 已毕业 |
| `banana` | 把香蕉放上红盘 | 32 | 255 | 562 | 5 | 已毕业 |
| `knob_turn` | 旋转旋钮，使红标朝向机械臂 | 19 | 255 | 489 | 5 | 已毕业 |
| `shelf_place` | 把蓝碗放到木箱顶上 | 20 | 255 | 610 | 5 | 已毕业 |
| `door_open` | 打开玩具微波炉门 | 20 | 255 | 519 | 5 | 已毕业 |
| `tee_place` | 把红色 T 形块放入对应轮廓 | 25 | 255 | 493 | 6 | 已毕业 |
| `hook_pull` | 用钩子将紫色方块从拱门下拉出 | 32 | 390 | 692 | 7 | 已毕业 |
| `square` | 把绿色方螺母套上红柱 | 20 | 255 | 508 | 6 | 已毕业 |
| `mug_hang` | 把红杯挂上木制杯架 | 24 | 270 | 607 | 5 | 已毕业 |
| `gear_mesh` | 把绿齿轮套上轴并与紫齿轮啮合 | 24 | 270 | 706 | 6 | 已毕业 |
| `drawer` | 把绿色胶囊放入打开的抽屉并推闭抽屉 | 60 | 278 | 557 | 10 | 已毕业 |
| `cup_stack` | 先把红杯套入绿杯，再把棕杯套入红杯 | 40 | 390 | 909 | 16 | 已毕业 |
| `color_sort` | 将方块分别放入同色托盘 | 45 | 525 | 873 | 20 | 进行中 |
| `sweep` | 拿起扫帚，将三个绿色方块扫入方框 | 46 | 525 | 841 | 26 | 进行中 |
| `shape_sorter` | 将四块积木分别插入对应形状的孔 | 80 | 525 | 991 | 29 | 进行中 |

## 代码与文档

```text
src/clab/
├── cell/                 # 工作站与机器人资产
├── control/              # 阻抗控制器
├── env/                  # 任务与场景构建
├── tasks/                # 原生任务与资产
├── expert.py             # 脚本专家基础动作
├── eval/                 # 回合动力学
├── rl/                   # 观测、复位库与运动学
│   └── tasks/            # 状态测量与想象动力学
├── algorithms/
│   └── supermimic/       # 网络与训练循环
└── cli/                  # 命令入口
```

- [KUKA 移植设计](docs/kuka_port.md) 与 [任务设计](docs/kuka_tasks.md)
- [SuperMimic 算法](docs/supermimic.md) 与 [历史工作流](docs/workflow.md)。当前命令以本页示例为准。

## 引用

使用本项目时，请引用本仓库及下方两篇论文。

```bibtex
@misc{zhou2026supermimicmanipulation,
  author = {Zhou, Zhiqiang},
  title = {{SuperMimic for Robot Manipulation}},
  year = {2026}
}
```

## 参考资料

- [SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://arxiv.org/abs/2610.28480) · [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)
- [OmniReset: Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning](https://arxiv.org/abs/2603.15789)
- [CLab](src/clab/VENDORED.md) · [mjlab](https://github.com/mujocolab/mjlab)

## 许可

本项目采用 [MIT 许可](LICENSE)。第三方代码与模型保留各自许可，包括 [CLab](src/clab/LICENCE.CLab)、[supermimic_vibed](src/clab/algorithms/supermimic/REFERENCE_LICENSE)、[iiwa](src/clab/cell/assets/lbr_iiwa7_r800/LICENSE) 和 [2F-85](src/clab/cell/assets/robotiq_2f85/LICENSE)。
