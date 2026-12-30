# 水墨江山

**[风过溪桥](docs/INK_WIND.md)**　打开 `sandboxes/ink-space/wind.html`，点「看点水」，在「观鹭」与「看风」之间切换。看同一阵风里，柳梢、桥影和芦苇哪处值得起笔。也可以自己按住等候，松手出喙。

**[溪桥两岸](docs/INK_REACH.md)**　打开 `sandboxes/ink-space/reach.html`，先选「隐舟观水」。沿老柳走向石埠，看桥洞里的远岸和水上倒影，再把舟子放回画面。

**[移舟换面](docs/INK_TURN.md)**　打开 `sandboxes/ink-space/turn.html`，沿岸走向船头，看旧拱线怎样洇开，新露出的篷口怎样接笔。同一机位可以切换整层平移、单一透视和保留侧面的画法。

**[一笔过肩](docs/INK_CARRY.md)**　打开 `sandboxes/ink-space/carry.html`，从桥岸凑近看舟子。拖动慢放，对看一口气写过披风和分段重起的区别，再试试脚后的船舷为什么要断开。

**[墨有多浓，哪一笔最费心](docs/INK_TONE.md)**　从李可染的暮色、丰子恺的柳梢和齐白石的虾头，回到舟子握篙。对读八件作品与渡口终帧，附缩尺测量及控腕、给墨配对试验。

**[给后笔留白](docs/INK_RESERVE.md)**　打开 `sandboxes/ink-space/reserve.html`，从一记灰墨看舟子怎样站稳。对照同样的船在预留和不预留时怎样落墨，沿石径看柳竹、蓑衣和水纹逐笔出现。

**[溪桥候渡](docs/INK_WALK.md)**　打开 `sandboxes/ink-space/walk.html`，沿着石径走到水边。把同样的 360 笔分给舟桥或集中在船上，再对照 720 笔细写。可关闭沿途续笔，单看图层如何移动。

**[下一笔画在哪里](docs/INK_INTENT.md)**　打开 `sandboxes/ink-space/intent.html`，比较同一场烟雨里的舟和桥，或同一片云山里的山峰与亭中人。可以逐笔查阅湿底、提墨、等候和省笔的选择，附十二则教材文字及出处。

项目用中国画的一笔一笔生成墨迹，再把笔迹放入有景深的山水空间。目前可以从动作回放一组有前后关系的笔，笔里的水墨会耗用，纸上的湿墨也会继续变化。侧锋的浓边、转折处的积墨仍与实写有差距。

**先试[一笔与一境](docs/INK_CHOICES.md)。** 下载仓库后，浏览器打开 `sandboxes/ink-space/index.html`。在「试一笔」里挪动第二片兰叶，看第三片怎样穿过前两叶的空隙。到「看尺度」固定纸宽与远近，把目光从小屋换到岸石，比较哪些笔该留下。

[屋宇试笔](docs/SPATIAL_INK.md)记录了平面扫描、十笔取形和空间墨迹的原理。原型与旧笔触引擎独立，方体和山居保留了「追一笔」。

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
