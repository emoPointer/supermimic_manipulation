# SuperMimic 机械臂操作（KUKA iiwa 7）

[English](README.md) · 简体中文

在 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo Warp）中为 **KUKA LBR iiwa 7 + Robotiq 2F-85** 训练 20 Hz 低维状态操作策略（无需图像输入）。本项目将 [SuperMimic](https://arxiv.org/abs/2610.28480)（经由可微学习世界模型反向传播优化策略）与 [OmniReset](https://arxiv.org/abs/2603.15789) 式专家复位课程迁移至 15 个脚本专家操作任务，目前已有 12 个任务通过原生 FP64 关节阻抗评估。

> 早期 ARX5 实现保留在 `main` 分支及其合并前历史记录中。

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/media/box_in_bin.gif" width="100%" alt="box_in_bin"><br><code>box_in_bin</code></td>
    <td align="center" width="33%"><img src="docs/media/banana.gif" width="100%" alt="banana"><br><code>banana</code></td>
    <td align="center" width="33%"><img src="docs/media/knob_turn.gif" width="100%" alt="knob_turn"><br><code>knob_turn</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/shelf_place.gif" width="100%" alt="shelf_place"><br><code>shelf_place</code></td>
    <td align="center" width="33%"><img src="docs/media/door_open.gif" width="100%" alt="door_open"><br><code>door_open</code></td>
    <td align="center" width="33%"><img src="docs/media/tee_place.gif" width="100%" alt="tee_place"><br><code>tee_place</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/hook_pull.gif" width="100%" alt="hook_pull"><br><code>hook_pull</code></td>
    <td align="center" width="33%"><img src="docs/media/square.gif" width="100%" alt="square"><br><code>square</code></td>
    <td align="center" width="33%"><img src="docs/media/mug_hang.gif" width="100%" alt="mug_hang"><br><code>mug_hang</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/gear_mesh.gif" width="100%" alt="gear_mesh"><br><code>gear_mesh</code></td>
    <td align="center" width="33%"><img src="docs/media/drawer.gif" width="100%" alt="drawer"><br><code>drawer</code></td>
    <td align="center" width="33%"><img src="docs/media/cup_stack.gif" width="100%" alt="cup_stack"><br><code>cup_stack</code></td>
  </tr>
</table>

每段 GIF 展示 3 个不同随机布局种子的完整确定性 `full_task` 成功回合（固定初始关节位姿出发、2 倍速、0 硬停；画面仅用于可视化）。

## 评估结果

使用导出的确定性策略在原生 FP64 关节阻抗控制与硬停判据下测得（**全部评估的非有限值均为 0**）。**留出集**汇总全部留出复位类别与 `full_task`（每类 100–256 个回合）；**1× / 2×** 为 100 个未见初始位姿种子在标准与双倍时限下的成功率。

| 任务 | 留出集 | `full_task` | 1× / 2× |
|---|---:|---:|---:|
| `box_in_bin` | **99.61%** | 100.00% | 99% / 99% |
| `banana` | **99.84%** | 99.22% | 100% / 100% |
| `knob_turn` | **99.69%** | 100.00% | 100% / 100% |
| `shelf_place` | **99.53%** | 99.22% | 99% / 99% |
| `door_open` | **99.69%** | 99.61% | 100% / 100% |
| `tee_place` | **100.00%** | 100.00% | 100% / 100% |
| `hook_pull` | **99.88%** | 100.00% | 99% / 100% |
| `square` | **95.31%** | 94.53% | 93% / 95% |
| `mug_hang` | **96.42%** | 93.75% | 93% / 96% |
| `gear_mesh` | **99.86%** | 99.00% | 98% / 98% |
| `drawer` | **93.38%** | 89.00% | 87% / 90% |
| `cup_stack` | **97.88%** | 91.00% | 87% / 91% |

- **控制延迟泛化**：在 `knob_turn` 上用 `--control-latency 0,1` 训练后，在固定 0 ms / 50 ms 延迟下分别达到 **99.00%**（1×/2× `99% / 99%`）与 **99.20%**（1×/2× `100% / 100%`），零非有限值。
- **尚未达标任务**：三个多物体长时序任务（`color_sort`、`sweep`、`shape_sorter`）的物理环境、脚本专家与复位库均已就绪，尚未达到完整任务毕业门槛（见下方[局限性分析](#局限性分析)）。

## 方法思路

SuperMimic 最初面向人形机器人动作跟踪，每一步都有稠密的跟踪奖励。机械臂操作截然不同：决定性的奖励是稀疏且依赖接触的成功判据（物体被支撑、完全松手并静止保持 0.5 s），且完整任务长度远超 16 步的想象视界。我们的迁移包含四个核心部分：

1. **用专家复位缩短有效视界（OmniReset）。** 沿脚本专家轨迹采样并经原生动力学验证一系列中间状态（接近、预抓取、已抓住、已抬起、目标上方、下放/套入等），与初始位姿（`full_task`）混合构成复位库。靠后的类别将稀疏的 `+10` 成功事件拉入 16 步想象视界内，再由 Critic 将价值逐步反向传递回完整任务。
2. **仅预测物理状态的轻量世界模型。** 世界模型不预测图像也不拟合奖励，由单个 5 隐层 MLP（452–484 万参数）根据实际执行指令与回合随机物理参数，预测关节、控制器设定点、夹爪与物体位姿/速度的增量。想象中的策略观测经可微正运动学从预测状态重建，与真实仿真观测误差约 1e-6。
3. **解析奖励与可微成功判据。** 想象奖励直接由物理状态解析计算；依赖接触的原生判据（如双指松手、物体支撑）在想象中替换为几何代理——前向采用硬阈值、反向采用平滑直通梯度，0.5 s 的保持计时则以解析计数器传递。
4. **严格隔离在想象层的塑形引导。** 在原生奖励梯度平坦的长距离运动或放稳后的松手/安全制动处，仅在想象展开中补充平滑引导项（`src/clab/rl/`）。真实数据采集、训练日志回报以及所有原生 FP64 硬停评估均使用未修改的原生任务与控制器。

每轮迭代用带探索噪声的当前策略采集 10,240 条真实转移；在 8 步开环窗口上拟合世界模型（4 个 epoch）；从回放缓存与复位起点（`--reset-start-fraction 0.25`）展开 16 步想象，结合时间反向传播最大化想象回报与 TD(λ) Critic 末值以更新 Actor（328–356 万参数，含世界模型与 Critic 总计低于 900 万参数），再使用混合优化器（Muon + Adam）更新 Critic。

## 局限性分析

将这套方法从 5 个单物体任务扩展到 15 个多样化操作任务的过程中，暴露出若干本质局限：

- **高度依赖逐任务手工想象塑形。** 由于 16 步想象缺乏原生接触物理，复杂的抓取、释放与插装转换仍需在 `src/clab/rl/tasks/` 下编写大量任务专属的几何代理与引导项，难以低成本推广到任意新任务。
- **多物体长时序任务遭遇短视界瓶颈。** 已通关的 12 个任务多为单物体或固定顺序的双物体任务（100–350 步），相邻复位类间隔接近 16 步。而尚未通关的 3 个多物体循环任务（`color_sort`、`sweep`、`shape_sorter`，900–1,600 步）单段搬运/转场跨度动辄 50–150 步，超过 99% 的 16 步想象窗口触达不到 `+10` 终奖，几乎完全依赖 Critic 外推。
- **Critic 自举膨胀与远期价值截断的两难。** 当想象轨迹很少触发终局时，不受约束的 Critic 末值容易膨胀至占策略优化目标的 70%–90% 以上，反压真实物理梯度并诱发“在终点附近悬停/持物不松手”的刷分行为；而若将自举上限收得过紧，又会压平跨越多轮任务的远期价值传递。
- **多类别均匀复位采样下的共享网络梯度冲突。** 将复位库扩至 20–29 类并均匀采样后，绝大多数类别处于抓取/搬运阶段（强闭爪梯度），而终局释放类仅占 3%–5%。在共享 Actor 的混合批次更新下，闭爪梯度极易淹没末端开爪释放梯度并导致释放坍缩，需要自适应逆向课程调度而非均匀采样。
- **依赖特权状态与脚本专家。** 当前策略直接输入低维仿真状态（无视觉输入），复位库也依赖仿真中的脚本专家轨迹；此外，紧凑世界模型在紧公差接触任务上对随机种子和检查点选择仍有一定敏感度，断点续训（`--resume`）需重新填充而非精确恢复回放缓存。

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
