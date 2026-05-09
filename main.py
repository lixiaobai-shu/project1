
import os
import random

import numpy as np
import open_clip
import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader
# UY and Real
from utils.data import CsvDataset
# Sim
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


def train(alpha):
    # dataset_path = r"C:\Users\Junjie Cao\Desktop\HFDdataset\Sim-HFD"
    # dataset_path = r"C:\Users\Junjie Cao\Desktop\HFDdataset\UY-HFD"
    dataset_path = r"C:\Users\Junjie Cao\Desktop\HFDdataset\Real-HFD"
    set_seed(42)
    clip_model, preprocess_train, preprocess = (
        open_clip.create_model_and_transforms('ViT-B-32', 'pretrained/open_clip_pytorch_model.bin'))
    # 创建 DataLoader 实例
    train_dataset = CsvDataset(
        image_filename=dataset_path + '/train/image_paths_test.txt',
        text1_filename=dataset_path + '/train/distances_test.txt',
        text2_filename=dataset_path + '/train/angles_test.txt',
        label_filename=dataset_path + '/train/labels_test.txt',
        transforms=preprocess_train,
    )
    val_dataset = CsvDataset(
        image_filename=dataset_path +'/val/image_paths_val.txt',
        text1_filename=dataset_path +'/val/distances_val.txt',
        text2_filename=dataset_path +'/val/angles_val.txt',
        label_filename=dataset_path +'/val/labels_val.txt',
        transforms=preprocess_train,
    )
    test_dataset = CsvDataset(
        image_filename=dataset_path +'/test/image_paths_test.txt',
        text1_filename=dataset_path +'/test/distances_test.txt',
        text2_filename=dataset_path +'/test/angles_test.txt',
        label_filename=dataset_path +'/test/labels_test.txt',
        transforms=preprocess_train,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=64,  # 你可以根据需要调整批次大小
        shuffle=True,
        num_workers=0,
        drop_last=True,
        collate_fn=collate_fn
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=64,  # 你可以根据需要调整批次大小
        shuffle=False,
        num_workers=0,
        drop_last=False,
        collate_fn=collate_fn
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=64,  # 通常使用与训练集相同的批次大小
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
    optimizer = optim.Adam(model.parameters())

    # 训练循环
    num_epochs = 30
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    best_f1 = 0.0
    best_accuracy = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_model_path = 'best_model.pth'  # 保存模型的路径
    for epoch in range(num_epochs):
        model.train()
        running_loss_train = 0.0
        loss_ce_all_train = 0.0
        loss_align_all_train = 0.0
        all_labels_train = []
        all_preds_train = []
        for batch in train_dataloader:
            images = batch['image'].to(device)
            text1 = batch['text1'].to(device)
            text2 = batch['text2'].to(device)
            labels = batch['label'].to(device)

            # 清零梯度
            optimizer.zero_grad()
            # 前向传播

            outputs, f11, f22 = model(images, text1, text2)
            # 计算损失
            loss_ce = criterion_ce(outputs, labels)
            loss_ce_all_train = loss_ce_all_train + loss_ce
            loss_align = criterion_align(f11, f22)
            loss_align_all_train = loss_align_all_train + loss_align
            loss = alpha * loss_ce + (1 - alpha) * loss_align
            running_loss_train = running_loss_train + loss.item()
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            # 收集所有标签和预测
            _, preds = torch.max(outputs, 1)
            all_labels_train.extend(labels.cpu().numpy())
            all_preds_train.extend(preds.cpu().numpy())

        model.eval()  # 设置模型为评估模式
        with torch.no_grad():  # 禁止梯度计算
            running_loss_val = 0.0
            loss_ce_all_val = 0.0
            loss_align_all_val = 0.0
            all_labels_val = []
            all_preds_val = []
            for batch in val_dataloader:
                images = batch['image'].to(device)
                text1 = batch['text1'].to(device)
                text2 = batch['text2'].to(device)
                labels = batch['label'].to(device)

                outputs, f11, f22 = model(images, text1, text2)

                # 计算损失
                loss_ce = criterion_ce(outputs, labels)
                loss_ce_all_val = loss_ce_all_val + loss_ce
                loss_align = criterion_align(f11, f22)
                loss_align_all_val = loss_align_all_val + loss_align

                loss = alpha * loss_ce + (1 - alpha) * loss_align
                running_loss_val += loss.item()

                # 收集所有标签和预测
                _, preds = torch.max(outputs, 1)
                all_labels_val.extend(labels.cpu().numpy())
                all_preds_val.extend(preds.cpu().numpy())
        accuracy, precision, recall, f1 = calculate_metrics(all_labels_val, all_preds_val, num_classes)
        print("train: ", calculate_metrics(all_labels_train, all_preds_train, num_classes))
        print("val: ", calculate_metrics(all_labels_val, all_preds_val, num_classes))
        print(
            f"Epoch [{epoch + 1}/{num_epochs}], Train_Loss: {running_loss_train / len(train_dataloader):.4f}, val_Loss: {running_loss_val / len(val_dataloader):.4f}")
        print(
            f"Loss_ce: {loss_ce_all_train.item() / len(train_dataloader):.4f}, "
            )
        print(
            f"Loss_ce: {loss_ce_all_val.item() / len(val_dataloader):.4f}, "
           )
        current_f1 = f1
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_accuracy = accuracy
            best_precision = precision
            best_recall = recall
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved at epoch {epoch + 1} with val F1 score: {best_f1:.4f}")

    print("训练完成, 最佳指标为： accuracy: ", best_accuracy, ", precision: ", best_precision, ", recall: ", best_recall,
          ", f1: ", best_f1)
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
    train(0.5)
