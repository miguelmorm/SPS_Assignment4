# helper_lib/creator.py
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_cifar10_loaders(data_dir="data", batch_size=128, num_workers=2):
    tf = transforms.Compose([
        transforms.ToTensor(),                       # [0,1]
        transforms.Normalize(mean=[0.5,0.5,0.5],
                             std=[0.5,0.5,0.5])     # [-1,1]
    ])
    train_ds = datasets.CIFAR10(root=data_dir, train=True,  download=True, transform=tf)
    test_ds  = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader
