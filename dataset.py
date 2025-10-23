import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

def get_dataloaders(data_dir, batch_size=32, val_split=0.2, img_size=224, augment=False, seed=42):
    transform_train = [transforms.Resize((img_size, img_size)), transforms.ToTensor()]
    if augment:
        transform_train = [
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2,0.2,0.2,0.02),
        ] + transform_train[1:]

    train_transform = transforms.Compose(transform_train + [
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size,img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
    val_len = int(len(full_dataset) * val_split)
    train_len = len(full_dataset) - val_len

    torch.manual_seed(seed)
    train_set, val_set = random_split(full_dataset, [train_len, val_len])
    val_set.dataset.transform = val_transform

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
