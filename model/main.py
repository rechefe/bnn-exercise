import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.autograd import Variable
from tqdm import tqdm

from bnn_model import BNN
from data_loader import get_mnist_data


# --------------------------
# Augmentation hook utilities
# --------------------------
def augment_first_layer_input(module, model_input):
    """Spatial-neighborhood stochastic flip augmentation (first-layer hook)."""
    _b, h, w = model_input[0].shape
    n_aug = args.n
    kernel = torch.ones((1, 1, 3, 3), device=model_input[0].device)
    images = (
        model_input[0].unsqueeze(1).repeat(1, n_aug, 1, 1).view(-1, h, w).unsqueeze(1),
    )  # [B*N, 1, H, W]
    flip_probs = torch.nn.functional.conv2d(images[0], kernel, padding="same").squeeze(1) / 9
    return torch.bernoulli(flip_probs)  # [B*N, H, W]


def augment_last_layer_input(module, model_input):
    """Feature-vector random sign flips (last-layer hook)."""
    _b, d = model_input[0].shape
    n_aug = args.n
    flip_prob = args.flip_prob
    augmented_input = model_input[0].unsqueeze(1).repeat(1, n_aug, 1)  # [B, N, D]
    noise = torch.bernoulli(torch.full_like(augmented_input, flip_prob))
    augmented_input = torch.where(noise == 1, -augmented_input, augmented_input)
    return augmented_input.view(-1, d)  # [B * N, D]


def binarize_and_aggregate_output(module, model_input, output):
    """Binarize logits and aggregate over augmentation replicas."""
    batch = output.shape[0] // args.n
    output = torch.sign(output)
    output = output.view(batch, args.n, -1).sum(dim=1)
    return output


# --------------------------
# Train / eval helpers
# --------------------------
def train_bnn(epoch, model, dataloader, criterion, optimizer, scheduler):
    """Train for one epoch and return (loss, accuracy)."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    tqdm_dataloader = tqdm(dataloader, desc="Training", leave=False)

    for images, labels in tqdm_dataloader:
        images, labels = images.to(device), labels.to(device)

        images, labels = Variable(images), Variable(labels)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        for p in list(model.parameters()):
            if hasattr(p, "org"):
                p.org.copy_(p.data.clamp_(-1, 1))
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        tqdm_dataloader.set_postfix({
            "loss": total_loss / (total + 1e-12),
            "accuracy": 100.0 * correct / total
        })

    accuracy = 100.0 * correct / total
    scheduler.step(total_loss / len(dataloader))
    return total_loss / len(dataloader), accuracy


# Validation function
def validate_bnn(model, dataloader, criterion):
    """Evaluate current model and return (loss, accuracy)."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100.0 * correct / total
    return total_loss / len(dataloader), accuracy


def histogram_inference(model, mode, dataloader, top_k):
    """Run augmentation-based inference and report top-1/top-k accuracy."""
    model.eval()


    last_layer = list(model.children())[-1]
    last_layer.register_forward_hook(binarize_and_aggregate_output)

    if mode == "first_aug_inf":
        layer_to_augment = list(model.children())[0]
        augmentation_hook = augment_first_layer_input
    elif mode == "last_aug_inf":
        layer_to_augment = last_layer
        augmentation_hook = augment_last_layer_input

    layer_to_augment.register_forward_pre_hook(augmentation_hook)

    correct_top1 = 0
    correct_topk = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Last Aug Inf Evaluation"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            topk_predictions = torch.topk(outputs, k=top_k, dim=1).indices
            correct_top1 += (topk_predictions[:, 0] == labels).sum().item()
            correct_topk += torch.any(topk_predictions == labels.view(-1, 1), dim=1).sum().item()
            total_samples += labels.size(0)

    accuracy_top1 = 100.0 * correct_top1 / total_samples
    accuracy_topk = 100.0 * correct_topk / total_samples

    preface = "First" if mode == "first_aug_inf" else "Last"

    print(f"{preface} Aug Inf - Top-1 Accuracy: {accuracy_top1:.2f}%")
    print(f"{preface} Aug Inf - Top-{top_k} Accuracy: {accuracy_topk:.2f}%")

# --------------------------
# CLI / setup
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Argument parsing
parser = argparse.ArgumentParser(description="BNN runner")
parser.add_argument(
    "mode",
    choices=["training", "inference", "first_aug_inf", "last_aug_inf"],
    help="Execution mode",
)
parser.add_argument(
    "--model",
    type=str,
    default=None,
    required=True,
    help="Model directory path (contains model.pth/config.yaml).",
)
parser.add_argument("--n", type=int, default=1, help="Number of augmentation replicas.")
parser.add_argument("--flip_prob", type=float, default=0.1, help="Probability of sign flip for last-layer augmentation.")
parser.add_argument("--top_k", type=int, default=1, help="Top-k used for augmented inference report.")
parser.add_argument("--config", type=str, help="Path to config file", default=None)
parser.add_argument("--bn_limit", type=int, help="Number of BN layers to consider", default=float("inf"))
parser.add_argument("--seed", type=int, default=1, metavar="S", help="Random seed (default: 1)")
args = parser.parse_args()

torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

# Load config: prefer existing model config, else use --config.
config_path = os.path.join(args.model, "config.yaml")
model_path = os.path.join(args.model, "model.pth")
load_existing_model = False
config = None
if os.path.exists(config_path):
    load_existing_model = True
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    args.config = config_path
elif args.config:
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
else:
    raise ValueError("Path to config file must be provided.")

train_loader, test_loader, classes, image_size = get_mnist_data(config["batch_size"])
image_size = image_size[0] * image_size[1]

os.makedirs(os.path.dirname(model_path), exist_ok=True)
model = BNN([image_size] + config["in_features"], classes, args.bn_limit).to(device)
if load_existing_model:
    model.load_state_dict(torch.load(model_path))


if args.mode == "training":
    lr = config["lr"]
    optimizer_name = config["optimizer"]
    weight_decay = config["weight_decay"]
    num_epochs = config["epochs"]

    optimizer = getattr(optim, optimizer_name)(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    best_loss = float("inf") if not load_existing_model else config["best_loss"]
    for epoch in range(num_epochs):
        train_loss, train_acc = train_bnn(epoch, model, train_loader, criterion, optimizer, scheduler)
        val_loss, val_acc = validate_bnn(model, test_loader, criterion)
        print(f"Epoch {epoch + 1}/{num_epochs}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        if val_loss < best_loss:
            best_loss = val_loss
            with open(config_path, "w") as f:
                config["best_loss"] = best_loss
                config["lr"] = scheduler.get_last_lr()[0]
                yaml.dump(config, f)
            torch.save(model.state_dict(), model_path)

elif args.mode == "inference":
    if not args.model:
        raise ValueError("Path to pre-trained model must be provided in inference mode.")

    model.load_state_dict(torch.load(model_path))
    val_loss, val_acc = validate_bnn(model, test_loader, nn.CrossEntropyLoss())
    print(f"Inference: Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

elif args.mode in ("first_aug_inf", "last_aug_inf"):
    if not args.model:
        raise ValueError("Path to pre-trained model must be provided in first_aug_inf mode.")

    model.load_state_dict(torch.load(model_path))
    histogram_inference(model, args.mode, test_loader, args.top_k)

