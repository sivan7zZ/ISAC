# ISAC v3.4.0

ISAC 对预训练的三维高斯场景做定预算压缩。方法在剪枝和恢复过程中保护小目标、物体边界和细长结构，输出标准三阶球谐（SH3）高斯 PLY 和训练检查点。压缩使用训练影像、相机位姿和自动生成的实例掩膜，无需人工语义或实例标签。

## 方法

- **剪枝评分**　以高斯位置和对数尺度的六维 Fisher 矩阵的对数行列式作为基础分数，加上连续边界项 `log(1 + 5B)`。其中 `B = 0.4 × 实例轮廓 + 0.3 × 渲染深度边缘 + 0.3 × RGB 边缘`。边界先验按训练视角的可见贡献汇总到高斯点。
- **结构保护**　实例保留配额限制小区域内的删点数量，局部连通性约束保护细长结构。恢复损失在 RGB 重建项上加入实例 ROI、边界和细结构损失，权重分别为 `0.02`、`0.01` 和 `0.005`。
- **预算调度**　第 15,700 步首次剪枝，此后每 500 步检查恢复情况，等待满 1,500 步时触发剪枝。前五轮删点预算按减半分配，并提前分摊超出末轮上限的部分。第 23,200 步执行末轮，回填前的删点比例上限为 40%。合并冗余高斯，并在各轮预算内为误差较大的区域回填高斯。全程更新 10,700 步，末轮后恢复 2,500 步。

## 安装

环境文件面向 Linux x86-64 和 NVIDIA GPU。编译需要 CUDA 11.x 工具包（含 `nvcc`）和支持 OpenMP 的 C++ 编译器。使用 CUDA 11.8 和 GCC 11 可构建本版扩展。若本机安装了多套工具链，先设置 `CUDA_HOME`、`CC` 和 `CXX`。

```bash
git clone --branch v3.4.0 https://github.com/sivan7zZ/ISAC.git
cd ISAC
conda env create -f environment.yml
conda env create -f environment-preprocess.yml
conda activate isac
export ISAC_PYTHON="$(command -v python)"
bash scripts/build.sh
bash scripts/run.sh scripts/check_cuda.py
```

## 准备场景

每个场景需要以下输入。

- 已训练的标准 SH3 PLY。它须使用与相机标定相同的坐标系，格式为小端二进制，包含 45 个高阶球谐字段。
- 场景目录，包含 `images/` 和 `sparse/0/`。影像为 PNG 或 JPEG，文件名与 `images.bin` 一致。相机须为去畸变的 `PINHOLE` 或 `SIMPLE_PINHOLE`，像素尺寸与影像一致。另需 `cameras.bin` 和 `points3D.bin`。
- 原版 ViT-H 掩膜权重。下载地址与校验值见 [权重与许可证](THIRD_PARTY_NOTICES.md)。

预处理按文件名排序，从第 0 张起每隔 8 张留一张作测试。其余视图用来生成掩膜、实例关联、恢复区域和连续边界先验。建议使用与原模型训练一致的影像尺寸。

```bash
conda activate isac-preprocess
python scripts/prepare_scene.py \
    --scene /path/to/scene \
    --source-ply /path/to/point_cloud.ply \
    --mask-checkpoint /path/to/vit-h.pth \
    --name scene \
    --ratios 10 20 30 50
```

同一场景的倍率共用 `output/scene/inputs/` 中的先验。预处理会为每个倍率生成配置，默认目标高斯数为 `round(原始高斯数 / 倍率)`。

## 压缩和评测

```bash
conda activate isac
bash scripts/run.sh isac.py --config output/scene/20x.json
```

将配置路径中的 `20x` 换成目标倍率。可以添加 `--dry_run` 查看流程，或使用同一配置加 `--resume` 从保存的状态恢复。已有先验时，可复制 [v3.4.0 配置模板](configs/v3.4.0/default.json)，填写对应的场景、PLY、先验路径和目标点数。

| 产物 | 相对于 `output/scene/20x/` 的位置 |
| --- | --- |
| 压缩 PLY | `stage3/point_cloud/iteration_25700/point_cloud.ply` |
| 训练检查点 | `stage3/chkpnt25700.pth` |
| 调度和各轮预算 | `stage3/run_args.json`、`stage3/rounds/` |
| 测试视角渲染和参考 RGB | `stage3/test/ours_25700/{renders,gt}/` |
| 平均和逐视角视觉指标 | `stage3/results.json`、`stage3/per_view.json` |

指标包括 PSNR、SSIM 和 LPIPS。LPIPS 使用 VGG v0.1，输入为 RGB 像素除以 255 后的 `[0,1]` 张量。首次评测时需要感知指标权重。

## 维护与许可

由 [@sivan7zZ](https://github.com/sivan7zZ) 维护。源码许可与依赖声明见 [LICENSE.md](LICENSE.md) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
