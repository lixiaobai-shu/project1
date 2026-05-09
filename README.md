# MF-HFD：基于多模态融合的隐秘尾随检测方法

## 项目简介

MF-HFD（Multimodal Behavioral Feature Fusion-based Hidden Follower Detection）是一种创新的隐秘尾随检测方法。针对隐秘尾随检测中时序建模能力不足与多模态语义差异问题，提出了时序状态融合模块和共享语义对齐模块，提升隐秘尾随检测的准确性和效率。
![alt text](流程图2.png)
## 项目结构

```
MF-HFD/
├── models/                    # 模型定义
│   ├── model.py              # 主模型架构（MultiModalModel）
│   ├── TSFM.py               # 时序状态融合模块
│   ├── SSAM.py               # 语义对齐注意力模块
│   ├── gpt2ts.py             # GPT-2时序编码器
│   └── embed.py              # 特征嵌入模块
├── utils/                     # 工具函数
│   ├── data.py               # 数据加载和预处理
│   ├── evaluation.py         # 评估指标计算
│   ├── loss.py               # 损失函数定义
│   └── utils.py              # 通用工具函数
├── pretrained/               # 预训练模型
│   ├── gpt2_model/           # GPT-2预训练模型文件
│   │   ├── config.json
│   │   ├── pytorch_model.bin
│   │   └── vocab.json
│   └── open_clip_pytorch_model.bin  # CLIP预训练模型
├── datasets/                 # 数据集目录
├── train.py                  # 训练脚本
├── test.py                   # 测试脚本
└── README.md                 # 项目说明文档
```

## 使用方法
1. 准备数据集
   - 将数据集放置在项目的`datasets`目录下

2. 训练模型
   ```bash
   python train.py
   ```
3. 测试模型
   ```bash
   python test.py
   ```

