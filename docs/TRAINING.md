# 运行与训练

## 单笔调用

`sandboxes/brush-toolbox/learning/` 保留原模块结构。给 Python 的模块搜索路径加入此目录，物理核心调用 `wet_dry.load_engine`，用 `ink_adversary.AdversarialInkObservation` 可以叠加当前多尺度外观。

```python
from pathlib import Path
from brush_api import render_stroke
from ink_adversary import AdversarialInkObservation
from wet_dry import load_engine

model_dir = Path("sandboxes/brush-toolbox/learning/results")
physics = load_engine(model_dir / "wet-dry/calibration.json", track_contact_water=True)
engine = AdversarialInkObservation(
    physics, model_dir / "ink-adversary/protected-without-xingjie.pt",
    seed=19, local_budget=True,
)
result = render_stroke(request, engine=engine)
```

完整的 `StrokeRequest`、连画三笔和账量例子在 [smoke.py](../sandboxes/brush-toolbox/learning/smoke.py)。权重以 `torch.load(..., weights_only=True)` 读取。当前物理校准和学习权重用于研究复现，实物质量和照片的光学量仍需配对标定。

## 研究入口

| 内容 | 入口 |
| --- | --- |
| 笔的物理状态 | `brush_api.py`、`brush_intent.py`、`wet_dry.py`、`wet_paper.py` |
| 训练接纸和连续供墨 | `learned_contact_eval.py`、`learned_release_eval.py`、`contact_transition_eval.py` |
| 多尺度基线与留出 | `ink_adversary_eval.py`、`ink_adversary_audit.py` |
| 细纹表示与递推 | `ink_latent_eval.py`、`ink_trajectory_eval.py`、`ink_trajectory_audit.py` |
| 最新实写局部模型 | `ink_neighborhood_eval.py`、`ink_neighborhood_join.py`、`ink_neighborhood_refine.py`，用 `ink_neighborhood_metrics.py --assembled` 核对组合 |
| 空间原型和旧方法 | `route-r02/`、`brush-lab/`、`sandboxes/blender-ink-bloom/` |

实写训练脚本在 `learning` 目录运行，使用本地 `.build/` 和各脚本指定的资料位置。教学参考包括 [清华教材](https://www.tup.tsinghua.edu.cn/upload/books/yz/071995-01.pdf)、[馆方国画示范](https://education.asianart.org/resources/an-introduction-to-chinese-brushpainting-techniques/)、[Gathered 侧锋课](https://www.gathered.how/arts-crafts/art/beginners-guide-to-chinese-brush-painting)、[艺学绘示范](https://www.youtube.com/watch?v=AtMX5-s1XTE) 和 [兴杰运笔实拍](https://www.youtube.com/watch?v=wVZN4Prx47g&t=187s)。图号、裁窗及本地路径可查 `prepare.py`、`paired_pose_eval.py`、`axis_ink_eval.py` 和同目录的参考标注 JSON。部分历史跑法还用到未随库附带的本地配准和中间结果。

最新局部匹配按整课留出。从本地参考图重建训练样本库后，可运行上述四个入口。保留兴杰、艺学绘、Gathered 三折的接缝和有界校正成品，以及四折初始匹配权重。匹配权重包含网络参数和样本名，运行该路线需本地原图。仓库提供的三笔复跑可以独立执行。

Blender 原型的背景裁窗及原文件写在 [sources.json](../sandboxes/blender-ink-bloom/assets/sources.json)。可从 R02 项目景片按记录裁切出背景，运行 `bake_ink.py` 或 `bake_dry.py` 再生成数据帧，由 `build_blender.py` 读取。

## 文字跟画

从仓库根目录执行下面的命令，可用已存的结构化输入跑六笔。输出包含逐笔纸、笔及账量，写入本地 `.build/`。

```sh
python -B sandboxes/text-to-brush/replay.py sandboxes/text-to-brush/input-B.json --engine learned --output sandboxes/text-to-brush/.build/review
```

只练习笔与纸时可以改用 `--engine wetdry`。在带有旧版 `engine/calibration.json` 的本地目录，回放器会优先取归档版本。[短皴对照](STONE_STUDY.md)始终取当前仓库的 wetdry。

## 暂缓的研究

教材练习可独立进行。保留下面三条路线，等有具体问题需要它们时再选用。

- **从画库学外观。** 旧设想是先借书法的逐笔轮廓初始化几何，再对大量高清画作自动拆笔、提特征，估计成迹参数的联合范围。可先用练习中的成对反例检验判断方法。若多课都缺同一种实写变化，再考虑定向取样。静图能供比较形态，交叠处的笔序、力度、供墨仍有多解。
- **从配对实写学动作响应。** 若同一动作在模型与可核验的示范中反复相反，先找能区分接触、供墨、纸湿的最小对照。下方保留原有采样计划。11 月另一份评审提出的八类程序、两档液量、两档浓度、三批重装共 96 段，属于更宽的备选设计。两份设计各有用途，本次未启动采集。
- **从反馈训练策略。** 先验证读图者能跨题稳定识别错误，能拒绝少画一笔、涂黑或模糊等取巧办法。若需要跨题学习选动作的策略，再定义状态、动作、奖励、训练和独立验证。届时与相同试画次数的固定规则和小范围搜索比较，按未见题的改进及成本决定是否继续。

### 原侧锋配对方案

1. **先把动作与成迹配对。** 从右手同一类侧锋拖笔开始，记录实物标尺、锋尖和笔腹接纸位置、落笔、行笔、连续减速、顿、提。先用已有视频核对字段。首批暂定三个独立批次，每批两档载墨、各四笔，整批留出。
2. **先学接纸与给墨。** 固定外观模型和种子，分别输入实写低频墨面、当前动力学粗场和新预测粗场，比较带方向的横向墨量、行转顿和收梢。再用预测粗场训练细纹，通过后增加同一支笔连画三笔、中锋和湿笔。
3. **联合评分与原图盲比。** 在同一物理尺度比较轮廓、偏心率、两边粗糙度、墨深和分布、飞白几何与相邻墨带、沿笔连续性及方向频谱。保留逐列保色及近似保谱的反例。若另训新模型，待独立批次优于基线并通过原像素盲比和反例检查，再替换现有引擎。

### 动作记录工具

[配对采样雏形](../sandboxes/brush-toolbox/learning/paired_capture.py)接收以下 JSON 字段，输出纸面像素尺寸、接纸区间、沿程速度和有符号的锋尖投影。动作帧先在视频和成迹上人工配准。该入口处理标注和缺测，尚不预测接纸与墨量。

| 字段 | 含义 |
| --- | --- |
| `stroke_id`、`batch_id`、`finished_scan` | 单笔及整批留出标识，成迹图的本地相对路径或索引 |
| `paper_mm`、`scan_shape_px` | 纸宽高和成迹栅格行列数 |
| `hand`、`load_unit`、`contact_width_mm` | 手别、法向力单位和已知接纸宽度 |
| `frames` | 按时间排列的 `Frame` 字段对象，`time_s`、`xy_mm`、`touching` 必填 |
| `brush_load` | `water_mg` 和 `solids_mg` 按笔尖、左笔腹、右笔腹排列，可用 `null` 标缺测 |
