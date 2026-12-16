# SuperMimic 机械臂操作（KUKA iiwa 7）

[English](README.md) · 简体中文

在 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo Warp）中为 **KUKA LBR iiwa 7 + Robotiq 2F-85** 训练 20 Hz 低维状态操作策略（无需图像输入）。本项目将 [SuperMimic](https://arxiv.org/abs/2610.28480)（经由可微学习世界模型反向传播优化策略）与 [OmniReset](https://arxiv.org/abs/2603.15789) 式专家复位课程迁移至 15 个脚本专家操作任务，目前已有 12 个任务通过原生 FP64 关节阻抗评估。

> 早期 ARX5 实现保留在 `main` 分支及其合并前历史记录中。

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

每段 GIF 展示 3 个不同随机布局种子的完整确定性 `full_task` 成功回合（固定初始关节位姿出发、2 倍速、0 硬停；画面仅用于可视化）。

## 评估结果

以下结果均基于上方展示的导出确定性策略，在原生 FP64 关节阻抗控制与硬停判据下测得（**全部评估的非有限值均为 0**）。**留出集**汇总全部留出复位类别与 `full_task`；**1× / 2×** 为 100 个独立初始位姿种子在标准及双倍时限下的成功率。

| 任务 | 轮次 | 留出集 | `full_task` | 1× / 2× |
|---|---:|---:|---:|---:|
| `box_in_bin` | 8,000 | **99.61%** (1275/1280) | 100.00% | 99% / 99% |
| `banana` | 8,000 | **99.84%** (1278/1280) | 99.22% | 100% / 100% |
| `knob_turn` | 6,000 | **99.69%** (1276/1280) | 100.00% | 100% / 100% |
| `shelf_place` | 3,051 | **99.53%** (1274/1280) | 99.22% | 99% / 99% |
| `door_open` | 6,000 | **99.69%** (1276/1280) | 99.61% | 100% / 100% |
| `tee_place` | 4,000 | **100.00%** (1792/1792) | 100.00% | 100% / 100% |
| `hook_pull` | 6,000 | **99.88%** (799/800) | 100.00% | 99% / 100% |
| `square` | 6,000 | **95.31%** (1464/1536) | 94.53% | 93% / 95% |
| `mug_hang` | 8,000 | **96.42%** (1481/1536) | 93.75% | 93% / 96% |
| `gear_mesh` | 8,000 | **99.86%** (699/700) | 99.00% | 98% / 98% |
| `drawer` | 6,000 | **93.38%** (747/800) | 89.00% | 87% / 90% |
| `cup_stack` | 6,000 | **97.88%** (1664/1700) | 91.00% | 87% / 91% |

- **控制延迟泛化**：在 `knob_turn` 上启用 `--control-latency 0,1` 训练至 6,000 轮，在固定 0 ms / 50 ms 延迟下分别达到 **99.00%**（1×/2× `99% / 99%`）与 **99.20%**（1×/2× `100% / 100%`），零非有限值。
- **进行中任务**：三个多物体长时序任务（`color_sort`、`sweep`、`shape_sorter`，时限 900–1,600 步）的物理环境、脚本专家与高密度复位库均已就绪，后续将在统一逆向课程框架中推进通关。

## 方法要点

- **原生仿真与想象塑形隔离**：真实采集与评估严格使用未修改的原生仿真、奖励与成功判据；可微奖励代理仅存在于 `src/clab/rl/` 的想象展开阶段。
- **专家复位课程**：沿脚本专家轨迹采集并经原生动力学验证的中间状态与初始位姿（`full_task`）混合采样，使短视界想象能够触达稀疏终局成功。
- **轻量可微世界模型**：单个 5 隐层 MLP 世界模型（452–484 万参数）结合可微正运动学，通过 16 步时间反向传播优化 328–356 万参数的 Actor（含 Critic 总计低于 900 万参数）。

## 快速上手

需 Linux、[uv](https://docs.astral.sh/uv/)（Python 3.13），仿真与训练需 NVIDIA GPU。

```bash
# 1. 安装依赖并运行纯 CPU 测试
uv sync --extra dev
uv run ruff check src tests && uv run pytest -m "not gpu"

# 2. 采集训练与留出复位库
uv run clab resets collect --task box_in_bin --per-category 4000 --out banks/box_in_bin/train.pt
uv run clab resets collect --task box_in_bin --per-category 256 --seed-start 1000000 \
  --out banks/box_in_bin/held_out.pt

# 3. 使用 SuperMimic 训练（可加 --control-latency 0,1 启用随机延迟）
uv run clab train supermimic --task box_in_bin --reset-bank banks/box_in_bin/train.pt \
  --num-envs 4096 --iterations 8000 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 4096 \
  --world-model-only-iterations 1000 --world-model-epochs 4 --async-overlap full \
  --action-noise 0.1 --action-noise-after-model-phase 0.1 --output runs/box

# 4. 原生 FP64 硬停评估
uv run clab eval policy --task box_in_bin --checkpoint runs/box/model_008000.pt \
  --bank banks/box_in_bin/held_out.pt --episodes-per-category 256 \
  --clab-seeds 100 --output runs/box/eval/model_008000.json
```

更多算法与任务细节见 [docs/supermimic.md](docs/supermimic.md) 与 [docs/kuka_tasks.md](docs/kuka_tasks.md)。

## 引用

如本仓库对你的研究有帮助，请引用本仓库及下方 SuperMimic 与 OmniReset 两篇论文：

```bibtex
@misc{zhou2026supermimicmanipulation,
  author = {Zhou, Zhiqiang},
  title  = {{SuperMimic for Robot Manipulation}},
  year   = {2026},
  url    = {https://github.com/emoPointer/supermimic_manipulation},
}
```

## 参考文献

本项目为独立移植与扩展实现，与两篇论文作者无从属关系，亦不复现原论文实验。

- **SuperMimic.** Q. Liao, Y. Shao, J. Long, K. Zakka, R. Horowitz, P. Abbeel, and K. Sreenath.
  *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model.*
  [arXiv:2610.28480](https://arxiv.org/abs/2610.28480), 2026.
  算法实现改编自 [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)（MIT 许可，原许可保留于 `src/clab/algorithms/supermimic/REFERENCE_LICENSE`）。
- **OmniReset.** P. Yin, T. Westenbroek, Z. Zhang, J. Tran, I. Dagnino, E. Shilamkar,
  N. Mbiziwo-Tiapo, S. Bagaria, X. Liu, G. Mullins, A. Kolobov, and A. Gupta.
  *Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning.* ICLR 2026.
  [arXiv:2603.15789](https://arxiv.org/abs/2603.15789) ·
  [项目主页](https://weirdlabuw.github.io/omnireset/) ·
  [UW-Lab/UWLab](https://github.com/UW-Lab/UWLab)。

```bibtex
@article{liao2026supermimic,
  title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author  = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and
             Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  journal = {arXiv preprint arXiv:2610.28480},
  year    = {2026},
}

@inproceedings{yin2026emergent,
  title     = {Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning},
  author    = {Yin, Patrick and Westenbroek, Tyler and Zhang, Zhengyu and Tran, Joshua and
               Dagnino, Ignacio and Shilamkar, Eeshani and Mbiziwo-Tiapo, Numfor and
               Bagaria, Simran and Liu, Xinlei and Mullins, Galen and Kolobov, Andrey and
               Gupta, Abhishek},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://arxiv.org/abs/2603.15789},
}
```

## 许可

本项目以 [MIT 许可](LICENSE) 发布。第三方代码与机器人模型保留各自许可：[supermimic_vibed](src/clab/algorithms/supermimic/REFERENCE_LICENSE)、[iiwa 7](src/clab/cell/assets/lbr_iiwa7_r800/LICENSE) 与 [Robotiq 2F-85](src/clab/cell/assets/robotiq_2f85/LICENSE)。
