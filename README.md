# 水墨江山

项目用中国画的一笔一笔生成墨迹，再把笔迹放入有景深的山水空间。目前可以从动作回放一组有前后关系的笔，笔里的水墨会耗用，纸上的湿墨也会继续变化。侧锋的浓边、转折处的积墨仍与实写有差距。

**先试[屋宇试笔](docs/SPATIAL_INK.md)。** 下载仓库后，浏览器打开 `sandboxes/ink-space/index.html`。用十笔从一张图片里取形，再看预设小屋怎样用十笔立起来。点「追一笔」能跟着檐口的飞白转到屋后。这个独立原型复用学习方法，笔迹另由程序生成。

[教材练习与看图改笔](docs/PRACTICE.md)保留了另一组可复查的练习。 先说清一笔要画出什么关系，画完看哪里没做到，再改一处动作。可直接复跑[六笔山石的短皴对照](docs/STONE_STUDY.md)。已有外观权重保留作对照，大规模收图与再训练[单列备查](docs/TRAINING.md#暂缓的研究)。

- [项目范围、接口与下阶段](docs/SCOPE.md)
- [学习笔记与当前结论](docs/LEARNING.md)
- [本地运行、训练与资料来源](docs/TRAINING.md)
- [当前证据与轮换规则](docs/EVIDENCE.md)

### 复跑三笔

用 Python 3.12。在仓库根目录运行以下命令，可用同一支笔连续画三笔并检查余墨、纸面状态和总光学深度。校准参数与多尺度外观权重随仓库提供。

```sh
python -m pip install -r sandboxes/brush-toolbox/learning/requirements.txt
python -B sandboxes/brush-toolbox/learning/smoke.py
```

[入山 R02](route-r02/README.md) 是固定游线 WebGL 演示，使用项目自带的景片资产。[笔触实验室 v0.21](brush-lab/README-v021.md) 保留旧的材料模拟和笔法程序。[景片接口](route-r02/BRUSH_ADAPTER_CONTRACT.md) 记录场景接线的墨层、内部覆盖和画幅约定。
