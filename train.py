import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataset import get_dataloaders
from models import SimpleCNN, get_transfer_model
from utils import save_checkpoint, compute_metrics

def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    train_loader, val_loader = get_dataloaders(args.data_dir, args.batch_size)

    model = SimpleCNN() if args.exp == 'scratch' else get_transfer_model(args.backbone, freeze_backbone=args.freeze_backbone)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr) if args.optimizer == 'adam' else optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    best_acc = 0
    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for imgs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}'):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        acc = correct / total
        print(f'Train Loss: {total_loss/len(train_loader):.4f}, Accuracy: {acc:.4f}')

        model.eval()
        val_correct, val_total = 0, 0
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predicted.cpu().numpy())

        val_acc = val_correct / val_total
        prec, rec = compute_metrics(y_true, y_pred)
        print(f'Val Accuracy: {val_acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}')

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(args.model_out, model, optimizer, epoch, best_acc)
            print(f'Saved best model with acc {best_acc:.4f}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, choices=['scratch', 'transfer'], default='scratch')
    parser.add_argument('--data_dir', type=str, default='data/train')
    parser.add_argument('--backbone', type=str, default='resnet18')
    parser.add_argument('--freeze_backbone', type=bool, default=False)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--optimizer', type=str, choices=['adam', 'sgd'], default='adam')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--model_out', type=str, default='checkpoints/best_model.pth')
    args = parser.parse_args()
    train(args)
