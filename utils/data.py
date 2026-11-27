from torchvision import datasets, transforms
from torch.utils.data import DataLoader

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def loaders(root='./data', batch_size=128, workers=2):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10(root, train=False, download=True, transform=test_tf)
    kwargs = dict(batch_size=batch_size, num_workers=workers, pin_memory=True)
    return (DataLoader(train, shuffle=True, **kwargs),
            DataLoader(test, shuffle=False, **kwargs))
            