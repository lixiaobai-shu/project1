import torch
from torch.utils.data import DataLoader
import open_clip

# 导入你自己的模块
from utils.data import CsvDataset
from models.model import MultiModalModel
from utils.utils import collate_fn
from models.gpt2ts import gpt2ts
from utils.evaluation import calculate_metrics


def cross_dataset_test():
    # =========================================================
    # 1. 核心配置区：修改这两个路径
    # =========================================================
    # 指向你的 Target 数据集（测试集），比如 UY-HFD
    target_dataset_path = r"D:\桌面文件\BF-HFD\datasets\UY-HFD"

    # 指向你在 Source 数据集（如 Real-HFD）上训练好的权重文件
    model_weights_path = 'best_model.pth'
    # =========================================================

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"正在使用 {device} 进行跨数据集测试...")

    # 2. 初始化模型结构 (必须和训练时完全一致)
    print("正在加载模型结构...")
    clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32',
                                                                      'pretrained/open_clip_pytorch_model.bin')
    ts_model = gpt2ts()
    num_classes = 2
    model = MultiModalModel(clip_model, ts_model, num_classes)

    # 3. 加载预训练权重
    print(f"正在加载源数据集权重: {model_weights_path}")
    model.load_state_dict(torch.load(model_weights_path, map_location=device))
    model.to(device)
    model.eval()  # 极其重要：设置为评估模式，关闭 Dropout 和 BatchNorm 更新

    # 4. 加载目标数据集 (这里我们直接读取 Target 数据集的 val 或 test 文件夹)
    # 注意：如果你的 UY-HFD 里面是 test 文件夹，请把下面的 'val' 改成 'test'
    print(f"正在加载目标数据集: {target_dataset_path}")
    test_dataset = CsvDataset(
        image_filename=target_dataset_path + '/val/image_paths_val.txt',
        text1_filename=target_dataset_path + '/val/distances_val.txt',
        text2_filename=target_dataset_path + '/val/angles_val.txt',
        label_filename=target_dataset_path + '/val/labels_val.txt',
        transforms=preprocess,  # 测试时直接使用基础的 preprocess 即可
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=4,
        shuffle=False,  # 测试时不需要打乱
        num_workers=0,
        drop_last=False,
        collate_fn=collate_fn
    )

    # 5. 开始前向推理
    print("开始零样本迁移推理 (Zero-shot Transfer)...")
    all_labels_test = []
    all_preds_test = []

    with torch.no_grad():  # 禁止梯度计算，节省显存并加速
        for batch in test_dataloader:
            images = batch['image'].to(device)
            text1 = batch['text1'].to(device)
            text2 = batch['text2'].to(device)
            labels = batch['label'].to(device)

            # 仅需要 outputs 用于分类，不需要特征 f11, f22 计算 loss
            outputs, _, _ = model(images, text1, text2)

            # 收集所有标签和预测
            _, preds = torch.max(outputs, 1)
            all_labels_test.extend(labels.cpu().numpy())
            all_preds_test.extend(preds.cpu().numpy())

    # 6. 计算并打印最终指标
    accuracy, precision, recall, f1 = calculate_metrics(all_labels_test, all_preds_test, num_classes)

    print("\n" + "=" * 50)
    print("跨数据集泛化实验结果 (Cross-Dataset Results):")
    print("=" * 50)
    print(f"Accuracy  (准确率): {accuracy:.4f}")
    print(f"Precision (精确率): {precision:.4f}")
    print(f"Recall    (召回率): {recall:.4f}")
    print(f"F1-Score  (F1分数): {f1:.4f}")
    print("=" * 50)


if __name__ == '__main__':
    cross_dataset_test()