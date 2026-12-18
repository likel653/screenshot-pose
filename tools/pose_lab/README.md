# Screenshot Pose · P0 / P1 开发安排

2026-12-15 · 第一轮实验完成。当前线上基线保持 v0.44。所有新代码独立放在 tools/pose_lab。以下排期按依赖关系排列，数量与门槛是建议值，可根据试验修订。没有创建后台定时任务。

[逐图对比](../../test_output/pose_lab/report.html) · [数据清单](../../test_output/pose_lab/pilot/manifest.json) · [角度与分组结果](../../test_output/pose_lab/metrics.json) · [回归日志](../../test_output/pose_lab/regression.log)

## 当前判断

优先研究怎样识别会退步的候选。四候选加轮廓在本轮均值最好，但坐姿和交叉腿各有一次明显误选。新增八个肘膝旋转假设后，事后最优均值只从 21.08° 降至 20.66°，实际评分器选出的均值反而从 24.00° 升至 24.60°。暂时保留扩展假设用于诊断。

## 任务与验收

| 顺序 | 任务 | 已有交付 | 下一步与验收 |
|---|---|---|---|
| 1 · P0-A | 自动生成样本 | generate.py 已回放 6 个动作，生成 12 个姿势、48 张图、每图 54 个关节及相机矩阵 | 先增加独立动作和另一套骨架。首批扩到约 500 张，建议至少 25 个动作家族、2 套骨架。每图有来源与哈希，投影自检小于 0.05 像素，无裁切。加入手掌朝向、遮挡、深度与部位标注，抽检动作和网格 |
| 2 · P0-B | 独立精度评测 | evaluate.py 可重算 v0.44 的六组源候选，并对新样本按家族做五折交叉验证 | 扩样前锁定开发、验证、盲测列表。按动作来源分组，镜像、改视角、轻微扰动与相邻帧不得跨组。另留从未参与调参的角色测试泛化。每次同时报告源模型和目标骨架误差、识别覆盖率、失败率、P95 和逐项退步 |
| 3 · P1-A | 质量评分和误选保护 | 已完成候选间差值回归，保存各折系数和选择结果 | 优先复盘下方两个失败样例。增加深度次序、前臂翻向、重投影残差与模型分歧特征。证据不足时保留原姿势并给出候选。将相同接口接到 SAM 四套直接候选和镜像复核，再单独评估 HaMeR、增强版和 WiLoR 的掌向及手指。对比各模型单用、已有 v0.44、评分器和事后最优 |
| 4 · P1-B | 多假设三维姿势 | 每图四套 RTMW3D 候选，另加八套等骨长的肘膝旋转候选 | 只针对高分歧部位扩展，增加关节限位、弯曲面、身体碰撞与相机透视复核。先比较候选上限，再看自动选择。进入 Blender 前验证目标 FK 还原，不把关节点假设冒充完整 127 骨骼 |
| 5 · P1-C | 分割与轮廓 | 纯色背景前景提取、肢体投影与掩码评分、带与不带轮廓对照 | 用真实照片和游戏截图测人物及部位分割，单独处理头发、裙摆和遮挡。用目标角色实际网格渲染闭环比较。分割失败时退回关节点方案 |
| 6 · 集成 | 插件试验开关 | 本轮未接入 Blender 正式插件 | 在相同输入、角色与设置下完成独立盲测。确认平均误差和 P95 同时改善，覆盖率不降，人工编辑不被覆盖。所有大幅退步必须可定位、可撤回。核对预览、打帧、重开和最终网格，再考虑设为默认 |

P0-A 和 P0-B 可交替推进。P1-A 先用现成缓存做研究，P1-B 和 P1-C 分别做增量对照，最后才合并。测试集一旦被用于修改规则，就转入开发集，另建盲测集。

## 第一轮实测

| 方案 | 身体平均误差 | P95 | 相对原框改善 / 退步 | 退步超过 5° |
|---|---:|---:|---:|---:|
| RTMW3D 原框 | 24.70° | 42.76° | — | — |
| 4 候选 | 24.93° | 45.63° | 14 / 19 | 3 |
| 4 候选加轮廓 | 24.00° | 41.17° | 17 / 18 | 2 |
| 12 候选 | 24.67° | 45.63° | 17 / 18 | 4 |
| 12 候选加轮廓 | 24.60° | 44.98° | 18 / 17 | 4 |

平均值按每图 8 段四肢与已知 Blender 控制关节的角度差计算。0.01° 内计持平。P95 是 48 个单图误差的第 95 百分位。新增假设固定肩腕或髋踝，绕连线将肘膝分别转动 ±25°，弱透视近似更新投影，不改变原工程和骨长。

- 首要复盘 control_seated_p001_v02。紧框使误差增加 12.85°，侧面显示下肢深度偏离，正面关键点看起来仍然接近。
- 第二项 control_crossed_p001_v03。镜像使误差增加 7.18°，需要核对前后腿与镜像方向。这里实验性地允许 RTMW3D 镜像直接参选，正式 SAM 流程仍只用镜像复核。
- 48 张图最大重投影标注误差约 0.00013 像素。纯色背景提取的前景与渲染 alpha 的平均交并比为 0.982。它只反映抠图质量。
- 输入固定为居中的单人合成图，使用 CPU 上的 RTMW 与 RTMW3D。预测使用合成后的 RGB，标注仅用于训练、检查和评价。按同一家族留出全部视角，训练时未使用该折标签。仅有一套 rig_D，当前结果不能外推到真实照片或其他角色。
- v0.44 原六组记录保留在 metrics.json 的 frozen 字段，使用 SAM 和原三套手模型缓存，统计的是重定向前的候选。与本轮 CPU 试验分开看。
- 已复算指标文件并核对 SHA-256 一致。这里只验证同一推理缓存的复算，未声称更换驱动或硬件后重新渲染逐字节一致。

## 本机复现

在截图插件项目根目录运行。依赖本机已有的 Blender 5.2、.venv_gpu、模型目录、原受控动作工程和旧评估缓存。所有输出写入新目录。去掉 --frozen 可以跳过旧版缓存对照。已有同版本推理可从未完成的样例继续。

```powershell
$env:PYTHONUTF8='1'
$base = 'test_output/pose_lab/run_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$project = (Get-Content test_output/acceptance_v1/controlled.json -Raw -Encoding utf8 | ConvertFrom-Json).project
$python = '.venv_gpu/Scripts/python.exe'
& D:\Blender\blender.exe -b --factory-startup --offline-mode -t 4 $project --python-exit-code 1 -P tools/pose_lab/generate.py -- --output "$base/data" --views 4 --variants 2
if ($LASTEXITCODE) { throw 'render failed' }
& $python -B tools/pose_lab/predict.py --dataset "$base/data" --models E:/Blender/ScreenshotPose/runtime --out "$base/predictions"
if ($LASTEXITCODE) { throw 'prediction failed' }
& $python -B tools/pose_lab/evaluate.py --dataset "$base/data" --predictions "$base/predictions" --output "$base/metrics.json" --frozen
if ($LASTEXITCODE) { throw 'evaluation failed' }
& $python -B tools/pose_lab/gallery.py --dataset "$base/data" --predictions "$base/predictions" --metrics "$base/metrics.json"
& $python -B -m unittest discover -s tests -p 'test_pose_lab.py'
```

同一骨架上增加视角只能扩充视角覆盖。新增动作和角色要先扩展数据来源及映射，不能只调大 views 或 variants 就算完成独立验收。
## 0.46.0 多解深度搜索回归

在项目根目录用 GPU 环境下的 Python 运行。先保留 v044、v045 与 pose_lab 的基准数据。

1. `python tools/pose_lab/sam_pilot.py` 从现有 48 张控制图生成 240 份 SAM 原生推理结果。需要本机原生运行器、local_runtime.json 和已安装权重。可复用已完成的二进制缓存。
2. `python tools/pose_lab/replay_depth.py` 用同一组起始姿势比较开启搜索前后的结果。输出 `test_output/v046/depth.json`。检查样本数、均值、深度判反、超过 60° 的骨段数和最大单图退步。
3. Blender 以 `--factory-startup --offline-mode` 打开 `test_output/acceptance_v1/受控姿势真值.blend`，加 `--python-exit-code 1 -P tools/pose_lab/blender_depth.py`。测试读取 6 组缓存，不保存源工程。结果在 `test_output/v046/rig/metrics.json`。

RTMW45 是上一轮四候选加轮廓择优并经保护规则筛选后的实验起点，依赖受控图背景。RTMW 使用单框作为起点，另外三框参与搜索。SAM 使用原框和两个辅助框。SAM5 先对五次推理择优，再做深度搜索。48 张图使用居中固定框，插件正常使用时由检测器定位。SAM6 复用原 6 组完整缓存。所有组均按相机坐标比较单位骨段，真值深度分量绝对值大于 0.2 且预测符号相反计一次判反。数据用于开发调参，不能代表独立泛化测试。

## 0.49.0 四肢组合与角色胶囊检查

依赖 0.47 的配对缓存和同一版 rig_D 受控工程。Blender 测试使用后台模式、工厂设置、离线，打开受控工程并设置 --python-exit-code 1。下述脚本不保存源工程。

1. Blender 执行 tools/pose_lab/scan_limb_profile.py，把可见蒙皮的静置网格统计保存到 test_output/v049/profile.json。
2. GPU Python 执行 tools/pose_lab/replay_limbs.py，读取缓存，检查骨长、深度、碰撞和方向误差，生成 48 张初筛和 6 个固定案例数据。标签只用于事后评估。
3. Blender 执行 tools/pose_lab/blender_depth.py -- --limbs 复核 6 个固定案例。加 --pilot 则复核上一步入选的压力测试身体候选，使用实际 SAM 骨架和 RTMW 身体观测，不启用手指和脚部精修。两次都对比同一输入开关四肢择优前后的骨架及求值网格。
4. test_output/v049/release/metrics.json 和 pilot_release/metrics.json 为 Blender 结果。actual_overlap 是相对躯干长度的胶囊重叠量，不能直接解释成真实网格穿插比例。
