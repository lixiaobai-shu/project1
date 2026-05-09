
import os
import random

import numpy as np
import open_clip
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader
from utils.data import CsvDataset
# from utils.data_sim import CsvDataset
from models.model import MultiModalModel
from utils.utils import collate_fn
from models.gpt2ts import gpt2ts
from utils.evaluation import calculate_metrics
from utils.loss import SemanticAlignmentLoss


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test(alpha):
    # dataset_path = r"C:\Users\Junjie Cao\Desktop\HFDdataset\Sim-HFD"
    # dataset_path = r"C:\Users\Junjie Cao\Desktop\HFDdataset\UY-HFD"
    #dataset_path = r"C:\Users\Junjie Cao\Desktop\HFDdataset\Real-HFD"
    dataset_path = r"D:\桌面文件\BF-HFD\datasets\Real-HFD"
    set_seed(42)
    clip_model, preprocess_train, preprocess = (
        open_clip.create_model_and_transforms('ViT-B-32', 'pretrained/open_clip_pytorch_model.bin'))
    # 创建 DataLoader 实例

    test_dataset = CsvDataset(
        image_filename=dataset_path +'/test/image_paths_test.txt',
        text1_filename=dataset_path +'/test/distances_test.txt',
        text2_filename=dataset_path +'/test/angles_test.txt',
        label_filename=dataset_path +'/test/labels_test.txt',
        transforms=preprocess_train,
    )  

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=4,  # 通常使用与训练集相同的批次大小
        shuffle=False,  # 测试集不需要打乱
        num_workers=0,
        drop_last=False,
        collate_fn=collate_fn
    )

    num_classes = 2
    ts_model = gpt2ts()
    model = MultiModalModel(clip_model, ts_model, num_classes)
    # 定义损失函数和优化器
    criterion_ce = nn.CrossEntropyLoss()
    criterion_align = SemanticAlignmentLoss()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    best_model_path = 'best_model.pth'  # 保存模型的路径
    model.load_state_dict(torch.load(best_model_path))  # 加载最优模型
    model.eval()  # 设置模型为评估模式
  
    with torch.no_grad():  # 禁止梯度计算
        running_loss_test = 0.0
        loss_ce_all_test = 0.0
        loss_align_all_test = 0.0
        all_labels_test = []
        all_preds_test = []

        for batch in test_dataloader:
            images = batch['image'].to(device)
            text1 = batch['text1'].to(device)
            text2 = batch['text2'].to(device)
            labels = batch['label'].to(device)

            # 前向传播
            outputs, f11, f22 = model(images, text1, text2)

            # 计算损失
            loss_ce = criterion_ce(outputs, labels)
            loss_ce_all_test += loss_ce

            loss_align = criterion_align(f11, f22)
            loss_align_all_test + loss_align

            loss = alpha * loss_ce + (1 - alpha) * loss_align
            running_loss_test += loss.item()

            # 收集所有标签和预测
            _, preds = torch.max(outputs, 1)
            all_labels_test.extend(labels.cpu().numpy())
            all_preds_test.extend(preds.cpu().numpy())

    # 计算测试集上的评估指标
    accuracy_test, precision_test, recall_test, f1_test = calculate_metrics(all_labels_test, all_preds_test,
                                                                            num_classes)

    print("\n测试集评估结果:")
    print(f"Test_Loss: {running_loss_test / len(test_dataloader):.4f}")

    print(
        f"Test Accuracy: {accuracy_test:.4f}, Precision: {precision_test:.4f}, Recall: {recall_test:.4f}, F1 Score: {f1_test:.4f}")
    return  accuracy_test, precision_test, recall_test, f1_test

if __name__ == '__main__':
    test(0.5)
