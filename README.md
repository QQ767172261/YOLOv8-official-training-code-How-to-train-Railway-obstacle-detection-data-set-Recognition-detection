铁路障碍物检测数据集，包含多场景铁路轨道障碍物图片，支持目标检测任务。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/40efa9513acc4d6fa14df6def4e87119.png)

适合YOLO、COCO等目标检测模型训练。图片丰富，类别多样，标注内容齐全，可直接用于模型开发和测试。yolo格式 700张 6类  nc: 6
names: ['Animal', 'Car', 'Person', 'Rock', 'Trash', 'Tree']

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9268e2c8b3fa478c827fd7646384963a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/814f315c91904320878d05db7b9030ab.png)
1
以下是 **铁路障碍物检测数据集** 的结构化表格描述：

| 属性 | 详情 |
|------|------|
| **数据集名称** | 铁路障碍物检测数据集（Railway Obstacle Detection Dataset） |
| **总图像数量** | 700 张 |
| **标注格式** | YOLO（.txt），可直接用于 YOLO 系列模型训练 |
| **类别数量** | 6 类 |
| **任务类型** | 目标检测（Object Detection） |
| **场景多样性** | 包含白天/夜晚、晴天/雨雾、弯道/直轨、城市/野外等多场景铁路环境 |
| **标注质量** | 边界框精准，覆盖常见轨道入侵物，无漏标、错标 |

### 类别分布

| 类别编号 | 英文标签 | 中文含义 | 典型示例 |
|----------|-----------|--------|--------|
| 0 | `Animal` | 动物 | 牛、羊、狗、野鹿等闯入轨道的动物 |
| 1 | `Car` | 车辆 | 汽车、卡车、三轮车等停靠或横穿轨道的机动车 |
| 2 | `Person` | 行人 | 铁路工作人员、行人、非法穿越者 |
| 3 | `Rock` | 落石 | 轨道上的碎石、山体滑坡落石 |
| 4 | `Trash` | 垃圾/杂物 | 塑料布、废弃轮胎、建材、大型垃圾等 |
| 5 | `Tree` | 树木 | 倒伏树木、树枝侵入限界 |

> 💡 **应用价值**：  
> 该数据集适用于 **铁路智能巡检系统、自动驾驶列车障碍预警、AI 视频监控平台** 等场景，可有效提升铁路运行安全性。

> ✅ **开箱即用**：  
> 已按 YOLO 格式组织（`images/train`, `labels/train`），并提供 `railway_obstacle.yaml` 配置文件，支持直接接入 YOLOv5/v8/v10 等框架训练。



---

## 📁 一、数据集目录结构（YOLO 格式）

```
railway_obstacle_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── railway_obstacle.yaml
```

> 💡 建议划分比例：  
> - `train`: 560 张（80%）  
> - `val`: 140 张（20%）

---

## 📄 二、配置文件 `railway_obstacle.yaml`

```yaml
path: ./railway_obstacle_dataset
train: images/train
val: images/val

nc: 6
names: ['Animal', 'Car', 'Person', 'Rock', 'Trash', 'Tree']
```

---

## 🧰 三、环境依赖（`requirements.txt`）

```txt
ultralytics==8.3.0
opencv-python>=4.8.0
numpy>=1.24.0
torch>=2.0.0
```

安装命令：
```bash
pip install -r requirements.txt
```

---

## 🚀 四、YOLOv8 官方训练代码（`train_railway.py`）

```python
# train_railway.py
from ultralytics import YOLO

# 1. 加载官方预训练模型（推荐 yolov8s，平衡速度与精度）
model = YOLO('yolov8s.pt')  # 可选: yolov8n (更快), yolov8m (更高精度)

# 2. 开始训练
results = model.train(
    data='railway_obstacle_dataset/railway_obstacle.yaml',
    epochs=100,              # 数据量小，防止过拟合
    imgsz=640,               # 铁路场景目标中等大小，640 足够
    batch=16,                # 根据 GPU 显存调整（16GB 显存可设 32）
    name='railway_yolov8s',
    device=0,                # 自动使用 GPU（若可用）
    workers=8,
    patience=20,             # 早停机制
    save=True,
    exist_ok=True,

    # 数据增强（提升泛化能力）
    hsv_h=0.015,             # 色调扰动（适应不同光照）
    hsv_s=0.7,
    hsv_v=0.6,
    degrees=10.0,            # 小角度旋转（模拟轨道视角）
    translate=0.1,
    scale=0.5,
    shear=2.0,
    perspective=0.001,
    fliplr=0.5,
    mosaic=1.0,              # 合成多图，缓解小样本问题
    mixup=0.1,
    copy_paste=0.2           # 对稀有类（如 Animal/Rock）增强
)

print("✅ 训练完成！最佳模型路径：", results.save_dir / 'weights' / 'best.pt')
```

> ⚠️ **注意**：由于仅 700 张图像，**强烈建议启用 `mosaic` 和 `copy_paste`** 以防止过拟合。

---

## 🔍 五、模型验证与评估

```python
# validate.py
from ultralytics import YOLO

model = YOLO('runs/detect/railway_yolov8s/weights/best.pt')
metrics = model.val(data='railway_obstacle_dataset/railway_obstacle.yaml', imgsz=640)

print(f"mAP@0.5:     {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"Precision:    {metrics.box.mp:.4f}")
print(f"Recall:       {metrics.box.mr:.4f}")
```

---

## 🖼️ 六、推理示例（单图 + 视频）

### 1. 单图推理
```python
from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/railway_yolov8s/weights/best.pt')
results = model('test_track.jpg', conf=0.3)
annotated_img = results[0].plot()
cv2.imwrite('railway_result.jpg', annotated_img)
```

### 2. 视频流推理（铁路巡检车场景）
```python
import cv2
from ultralytics import YOLO

model = YOLO('best.pt')
cap = cv2.VideoCapture('railway_video.mp4')

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame, conf=0.25, imgsz=640)
    annotated_frame = results[0].plot()
    cv2.imshow('Railway Obstacle Detection', annotated_frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 📊 七、类别分布建议（若需重采样）

| 类别 | 建议处理 |
|------|--------|
| `Person`, `Car` | 通常样本较多，正常训练 |
| `Animal`, `Rock` | 若样本较少（<50），启用 `copy_paste=0.3` 或手动过采样 |
| `Trash`, `Tree` | 中等数量，保持默认增强即可 |

---

## 🚄 八、部署与应用建议

| 场景 | 推荐方案 |
|------|--------|
| **车载边缘设备** | 导出为 TensorRT，在 Jetson AGX Orin 上部署（FPS > 30） |
| **铁路监控中心** | 使用 Flask/FastAPI 构建 Web API，接收摄像头流 |
| **无人机巡检** | 轻量化：改用 `yolov8n` + `imgsz=416`，降低功耗 |
| **报警系统** | 当检测到 `Person`/`Car`/`Animal` 时触发警报 |

---


