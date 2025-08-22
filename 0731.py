# -*- coding: utf-8 -*-

import os
import math
import argparse
import random
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils as vutils
import matplotlib.pyplot as plt

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--beta1', type=float, default=0.5)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--z_dim', type=int, default=100, help='latent noise dim')
    parser.add_argument('--emb_dim', type=int, default=50, help='label embedding dim')
    parser.add_argument('--save_every', type=int, default=2, help='save sample grid every N epochs')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def save_image_grid(tensor, path, nrow=10):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    grid = vutils.make_grid(tensor, nrow=nrow, normalize=True, value_range=(-1, 1))
    plt.figure(figsize=(nrow, max(1, tensor.size(0)//nrow)))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', pad_inches=0)
    plt.close()

class Generator(nn.Module):
   
    def __init__(self, z_dim=100, num_classes=10, emb_dim=50):
        super().__init__()
        self.emb = nn.Embedding(num_classes, emb_dim)
        in_dim = z_dim + emb_dim

        # 先用全连接把向量映射成 128×7×7 的特征图，再用反卷积上采样到 28×28
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.ReLU(True),
        )
        self.deconv = nn.Sequential(
            # 128x7x7 -> 64x14x14
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 64x14x14 -> 1x28x28
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),
            nn.Tanh(),  # 输出范围 [-1, 1]
        )

    def forward(self, z, y):
        y_emb = self.emb(y)        # (B, emb_dim)
        x = torch.cat([z, y_emb], dim=1)
        x = self.fc(x)
        x = x.view(x.size(0), 128, 7, 7)
        x = self.deconv(x)
        return x


class Discriminator(nn.Module):
    
    def __init__(self, num_classes=10, emb_dim=50):
        super().__init__()
        self.emb = nn.Embedding(num_classes, emb_dim)
        # 把 label embedding 线性映射到 28*28，再 reshape 成 (1,28,28)
        self.to_label_map = nn.Sequential(
            nn.Linear(emb_dim, 28 * 28),
        )

        self.conv = nn.Sequential(
            # in: 2x28x28
            nn.Conv2d(2, 64, 4, 2, 1),  # 64x14x14
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1),  # 128x7x7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
            nn.Sigmoid()
        )

    def forward(self, x, y):
        y_emb = self.emb(y)  # (B, emb_dim)
        y_map = self.to_label_map(y_emb).view(-1, 1, 28, 28)
        x_cat = torch.cat([x, y_map], dim=1)  # (B,2,28,28)
        h = self.conv(x_cat)
        out = self.head(h)
        return out

def main():
    args = get_args()
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # 映射到 [-1,1]
    ])
    train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    # Models
    G = Generator(z_dim=args.z_dim, num_classes=10, emb_dim=args.emb_dim).to(device)
    D = Discriminator(num_classes=10, emb_dim=args.emb_dim).to(device)

    # Optims & Loss
    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    bce = nn.BCELoss()

    # 固定噪声 & 标签用于可视化（每类各取一张）
    fixed_z = torch.randn(10, args.z_dim, device=device)
    fixed_y = torch.arange(0, 10, dtype=torch.long, device=device)

    os.makedirs('samples', exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        G.train(); D.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for imgs, labels in pbar:
            imgs = imgs.to(device)         # (B,1,28,28)
            labels = labels.to(device)

            B = imgs.size(0)
            real = torch.ones(B, 1, device=device)
            fake = torch.zeros(B, 1, device=device)

            # real
            D_real = D(imgs, labels)
            loss_D_real = bce(D_real, real)

            # fake
            z = torch.randn(B, args.z_dim, device=device)
            y_fake = labels  # 使用同一批次的标签条件
            with torch.no_grad():
                x_fake = G(z, y_fake)
            D_fake = D(x_fake.detach(), y_fake)
            loss_D_fake = bce(D_fake, fake)

            loss_D = loss_D_real + loss_D_fake
            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            z = torch.randn(B, args.z_dim, device=device)
            x_fake = G(z, y_fake)
            D_fake_for_G = D(x_fake, y_fake)
            loss_G = bce(D_fake_for_G, real)

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            pbar.set_postfix(loss_D=float(loss_D.item()), loss_G=float(loss_G.item()))

        # 保存样张
        if epoch % args.save_every == 0 or epoch == args.epochs:
            G.eval()
            with torch.no_grad():
                sample = G(fixed_z, fixed_y).cpu()
            save_image_grid(sample, f'samples/epoch_{epoch:03d}.png', nrow=10)

        # 保存权重
        torch.save({
            'G': G.state_dict(),
            'D': D.state_dict(),
            'args': vars(args),
            'epoch': epoch
        }, f'checkpoints/cgan_epoch_{epoch:03d}.pt')

    print("Training finished. Samples saved in ./samples, checkpoints in ./checkpoints")

if __name__ == "__main__":
    main()
