# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision
import torchvision.transforms as transforms
import os
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm

# Pets 数据集类
class PetsDataset(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.image_paths = []
        self.labels = []
        classes = sorted(os.listdir(root))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        for cls in classes:
            cls_folder = os.path.join(root, cls)
            for fname in os.listdir(cls_folder):
                if fname.endswith(("jpg", "png", "jpeg")):
                    self.image_paths.append(os.path.join(cls_folder, fname))
                    self.labels.append(self.class_to_idx[cls])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

# 参数
parser = argparse.ArgumentParser(description="PyTorch CIFAR10 & Pets Training")
parser.add_argument('--dataset', default='cifar10', choices=['cifar10', 'pets'], help='选择数据集')
parser.add_argument('--transfer', action='store_true', help='是否使用迁移学习')
parser.add_argument('--lr', default=0.1, type=float, help='学习率')
parser.add_argument('--epochs', default=20, type=int, help='训练轮数')
parser.add_argument('--batch_size', default=128, type=int, help='批大小')
parser.add_argument('--pets_path', default='./pets', help='Pets 数据集路径')
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 数据预处理
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406),
                         (0.229, 0.224, 0.225)),
])

transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406),
                         (0.229, 0.224, 0.225)),
])

if args.dataset == 'cifar10':
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    num_classes = 10
elif args.dataset == 'pets':
    trainset = PetsDataset(os.path.join(args.pets_path, "train"), transform=transform_train)
    testset = PetsDataset(os.path.join(args.pets_path, "test"), transform=transform_test)
    num_classes = len(set(trainset.labels))

trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=0)
testloader = DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=0)

# 模型
if args.transfer:
    from torchvision.models import resnet18, ResNet18_Weights
    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    for param in net.parameters():
        param.requires_grad = False
    net.fc = nn.Linear(net.fc.in_features, num_classes)  # 只训练最后一层
else:
    net = torchvision.models.resnet18(weights=None, num_classes=num_classes)

net = net.to(device)
if device == 'cuda':
    cudnn.benchmark = True

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(filter(lambda p: p.requires_grad, net.parameters()),
                      lr=args.lr, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

# 训练 & 测试
train_losses, test_losses = [], []
train_accs, test_accs = [], []

def train(epoch):
    net.train()
    correct, total, train_loss = 0, 0, 0
    loop = tqdm(trainloader, desc=f"Epoch [{epoch+1}/{args.epochs}] Training")
    for inputs, targets in loop:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        loop.set_postfix(loss=loss.item(), acc=100.*correct/total)

    train_losses.append(train_loss/len(trainloader))
    train_accs.append(100.*correct/total)

def test(epoch):
    net.eval()
    correct, total, test_loss = 0, 0, 0
    with torch.no_grad():
        loop = tqdm(testloader, desc=f"Epoch [{epoch+1}/{args.epochs}] Testing")
        for inputs, targets in loop:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            loop.set_postfix(loss=loss.item(), acc=100.*correct/total)

    test_losses.append(test_loss/len(testloader))
    test_accs.append(100.*correct/total)

# 主循环
for epoch in range(args.epochs):
    train(epoch)
    test(epoch)
    scheduler.step()

# 绘图
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(test_losses, label='Test Loss')
plt.legend()
plt.title("Loss Curve")

plt.subplot(1,2,2)
plt.plot(train_accs, label='Train Acc')
plt.plot(test_accs, label='Test Acc')
plt.legend()
plt.title("Accuracy Curve")

plt.savefig("training_curve.png")
plt.show()
