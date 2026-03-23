"""Dataset/data-loader helpers for supported assignments."""

import torch
from torchvision import datasets, transforms


def get_mnist_data(batch_size):
    """Return MNIST train/test loaders and metadata.

    Returns:
        tuple: (train_loader, test_loader, num_classes, image_size)
    """
    mnist_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST(
            "../data/MNIST",
            train=True,
            download=True,
            transform=mnist_transform,
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = torch.utils.data.DataLoader(
        datasets.MNIST(
            "../data/MNIST",
            train=False,
            transform=mnist_transform,
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    return train_loader, test_loader, 10, (28, 28)
