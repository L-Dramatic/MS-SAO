# 论文实验的 13 张图像

[主实验加载函数](../experiment.py) 先读取 scikit-image 的八张样例图，再补入本目录中尚未加载的图片（按文件名去重）。原实验比较十张图，返修补充 BrainMRI、Retina 和 Satellite 三张图。保存的 PNG 均为灰度图；图像尺寸在校验表中按宽 × 高列出。

## 图像来源

| 论文数据名 | 实验阶段 | 来源与处理 |
|---|---|---|
| Airplane、Baboon | 原实验 | [原下载脚本](../download_images.py) 记录的地址分别为 [airplane.bmp](https://www.hlevkin.com/hlevkin/TestImages/airplane.bmp) 和 [baboon.bmp](https://www.hlevkin.com/hlevkin/TestImages/baboon.bmp)，转换为灰度 PNG。工作目录没有附原始下载回执或单独授权文件。 |
| Astronaut | 原实验 | `skimage.data.astronaut()`，NASA 的宇航员 Eileen Collins 照片，按 `rgb2gray` 灰度化。 |
| Cameraman | 原实验 | `skimage.data.camera()`，摄影者 Lav Varshney，CC0。 |
| Coffee | 原实验 | `skimage.data.coffee()`，摄影者 Rachel Michetti，CC0，按 `rgb2gray` 灰度化。 |
| Coins | 原实验 | `skimage.data.coins()`，Brooklyn Museum 馆藏图像。 |
| Brick、Chelsea、HubbleDF、Moon | 原实验 | 分别调用 `skimage.data.brick()`、`chelsea()`、`hubble_deep_field()`、`moon()`。Brick 来自 CC0Textures，Chelsea 由 Stefan van der Walt 提供，HubbleDF 来自 NASA/HubbleSite。四张图由加载函数读取，本目录未另存 PNG。 |
| BrainMRI | 返修 | `skimage.data.brain()` 的第 2 层（索引 1），在该层上做最小值–最大值归一化到 0–255。原体数据为 [University of North Carolina Volume Rendering Test Data Set](https://graphics.stanford.edu/data/voldata/)。 |
| Retina | 返修 | `skimage.data.retina()`，原图为 Mikael Häggström 发布的[眼底照片](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg)（CC0）。灰度化、中心方形裁剪，再用 Lanczos 插值缩放到 512 × 512。 |
| Satellite | 返修 | [返修图像准备脚本](../../revision/download_new_images.py) 列出 [USC-SIPI 图库](https://sipi.usc.edu/database/) `misc` 卷的候选项 5.1.10 和 5.2.09；记录未注明具体命中项。归档 PNG 用下面的校验值识别。 |

[scikit-image 官方图像目录](https://scikit-image.org/docs/stable/api/skimage.data.html) 提供各样例的来源和使用条件。第三方图像保留各自来源的权利和许可条件，仓库代码的许可不覆盖图像。

## 复现时的图像选择

主实验由加载函数发现图片，新增 PNG 会改变场景数。要对照历史十图结果，使用原实验十张的名单；验证返修三图可用 [返修专用实验入口](../../revision/run_new_images_experiment.py)。[原始 10 图记录](../../experiments/results/segmentation_per_run.csv) 和 [合并 13 图记录](../../revision/results/merged_per_run.csv) 均可直接读取。

历史图像准备脚本还会尝试下载实验未使用的图片。返修准备脚本优先尝试下载超声；回退到眼底图时，它把结果写为 `Ultrasound.png`。定稿使用的是本目录的 `Retina.png`。本目录已保存对应输入。

## 归档 PNG 校验

以下 SHA-256 针对 PNG 文件字节。相同像素重新编码为 PNG 后，文件哈希可能不同。

| 文件 | 尺寸 | SHA-256 |
|---|---|---|
| [Airplane.png](Airplane.png) | 512 × 512 | `1c669160c49d3f4948c956d0e09e8d817601ef481b8b223c29a2a4e2f818a739` |
| [Astronaut.png](Astronaut.png) | 512 × 512 | `067de6a0552168ae84979bc63e94f63a76511d885ce771aefe0750e698eeae4e` |
| [Baboon.png](Baboon.png) | 512 × 512 | `f683b9b318e97924b24cdce584432f888413928142b8c0de3aa4d9e0eaa05aa9` |
| [BrainMRI.png](BrainMRI.png) | 256 × 256 | `62ad1a7ba16b5760f1ff083b0472a026dd23e3be69dc5dc7a3e85b3d469764fc` |
| [Cameraman.png](Cameraman.png) | 512 × 512 | `ffd02455471de684a50e0d887bb6516398530d0ea08b2fc6cef4ce210b4e36a1` |
| [Coffee.png](Coffee.png) | 600 × 400 | `f4f673ef7a5ae8efdd92906e3b59637500ab63817c42c2b1419440723d8b79cc` |
| [Coins.png](Coins.png) | 384 × 303 | `4eb5213d0e9ddc2b9b05efd004b166d86cef525a991b4c05e44d080e82c8c01e` |
| [Retina.png](Retina.png) | 512 × 512 | `7fb059337c9d81e820e2b8667a8e48521fbda99c62a7558ae10c44310ff773a2` |
| [Satellite.png](Satellite.png) | 256 × 256 | `a825b0ffc4f5d77ad21bd9dacb62b0ed185bff97c41cf1cbc6f60837f513e35e` |
