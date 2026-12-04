# 复现 U08 的导航评测

U08 使用两个采样副本。每个副本运行 Loop6004 导航策略与 E8 STOP 适配器，以及作者 Memoir TSSM9501 策略。四条模型流共享一条物理轨迹，按冻结规则在合法候选上合并动作概率。评测使用五步想象、历史检索上限 10，两个副本的推理种子为 `s` 和 `37591+s`。[权重指纹与方法定义](../../outputs/memoir-spl-budget-20261204/full/access/SR2-20261204-U08/method.json) · [决策实现](../../outputs/memoir-world-sampling-20261203/mc.py)

## 在干净检出中核对源码

在本仓库根目录运行以下命令。校验只需 Python 标准库和 Git。

```sh
python3 repro/memoir-u08/verify.py
```

评测器会核对 Memoir 源码的 Git HEAD。发布物 `runtime.bundle` 仅包含我们在 Memoir 基础分支上增加的两个源码提交。以下命令在新的目录中重建评测所用的代码，保留原提交 SHA。

```sh
bundle="$PWD/repro/memoir-u08/runtime.bundle"
git clone --depth=1 --single-branch --branch codex/loop-pretrain-colab-20261127 \
  git@github.com:BabyDrangoner/Memoir.git Memoir-u08
git -C Memoir-u08 bundle verify "$bundle"
git -C Memoir-u08 fetch "$bundle" HEAD
git -C Memoir-u08 checkout --detach FETCH_HEAD
git -C Memoir-u08 rev-parse HEAD
```

所需前置提交为 `0edd4133e2f433eac9b479e470d9850ec0394f2c`，最终 HEAD 为 `b2010464ace2b14bb57539f1bdf4488971ae4c54`。本仓库中的冻结实验源码使用试验时的目录结构与文件内容，以便复验逐文件 SHA。

## 在配好资产的 4060 WSL 上运行 val_seen

运行环境需要 MatterSim、冻结的 PyTorch 环境、R2R 标注、tour、连通图及 CLIP 视图特征，以及以下训练产物。训练根目录 `/home/xxl/memoir-full-20261119/experiments/memoir-loop-author-ir2r-20261129` 中的 `Memoir` 指向上面的源码，并含离线 BERT 资源。原机器的 `activate.sh` 设置 CUDA、Python 和数据集路径。实际环境使用 Python 3.11.16、PyTorch 2.5.1+cu121、NumPy 1.26.4、Transformers 4.44.2。[运行环境与辅助源码指纹](runtime.json)[加载代码与路径](../../outputs/memoir-dual-world-pilot-20261203/runner/run.py) · [val_seen 数据指纹](../../configs/memoir_u08_b4_val_seen_20261205.json)

| 所需资产 | 运行代码读取的位置 |
|---|---|
| 初始化模型与运行身份 | 训练根目录下的 `initial/full-model.pt`、`run/ir2r-b2/identity.json` |
| 第 6,004 步快照 | `run/ir2r-b2/checkpoints/snapshots/step-000000006004-f52cc307ea744e48a75d4d84a1fc1946/`，含 state、head、manifest 和 COMMITTED |
| 作者 IR2R 权重 | `/home/xxl/projects/memoir-smoke-20261022/datasets/R2R/outputs/ir2r_result/ckpts/best_val_unseen` |
| 已训练 E8 STOP 适配器 | 实验归档下的 `memoir-loop-stop-20261203/fit/adapter.pt` |

新检出可使用自己的输出目录，同时读取 WSL 上已有的受检资产。下面以新检出作为当前目录，用链接读取原资产盘上的适配器。若链接位置已有受检适配器，可直接运行最后一条命令。

```sh
mkdir -p outputs/memoir-loop-stop-20261203/fit
ln -s /home/xxl/runs/memoir-loop-stop-20261203/fit/adapter.pt \
  outputs/memoir-loop-stop-20261203/fit/adapter.pt
U08_RUNS="$PWD/outputs" bash scripts/memoir_u08/seen_4060/run.sh \
  configs/memoir_u08_b4_val_seen_20261205.json
```

队列按 seed 0、1、2 评测 batch 4，每个 seed 处理 1,011 条指令。完整轨迹和实际运行记录保留在 `$U08_RUNS/memoir-u08-seen-b4-20261205`。资产 SHA、原始源码提交、推理设置与运行方法均由评测器在加载时校验。[执行入口](../../scripts/memoir_u08/seen_4060/evaluate.py)

## 复算 val_unseen 的 batch 对照

下列命令在具备归档原始轨迹的环境中复算已完成的 batch 8 与 batch 2 全量对照，以及相同 198 条指令上的六种 batch。安装本仓库的 NumPy 和 NetworkX 依赖后，`--outputs` 指向归档实验目录的公共父目录，`--r2r` 指向含 annotations 和 connectivity 的 R2R 目录。

```sh
python3 scripts/analyze_memoir_u08_batch_quality.py \
  --outputs /home/xxl/runs --r2r "$MEMOIR_DATASETS/R2R"
```

全量轨迹、特征、检查点与模型权重由资产归档保管。Git 中发布的是运行源码、冻结配置、访问账本和小型结果。历史测速协议及其登记时间保留原身份，新增 `val_unseen` 推理需按项目验证账本登记。[测速协议](../../outputs/memoir-u08-speed-r3-20261205/protocol.json) · [配对分析](../../results/memoir/20261205-u08-batch-quality/README.md) · [已保存的六组吞吐](../../results/memoir/20261205-u08-4060-throughput/README.md)
