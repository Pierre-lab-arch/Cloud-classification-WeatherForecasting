"""
Entraîne un classifieur de types de nuages sur le dataset CCSN par transfer learning.

Structure de dossier attendue (standard pour CCSN) :
    CCSN/
      Ac/   (ou Altocumulus/)
        image1.jpg
        image2.jpg
      As/
        ...
      Cb/
      ...

Installation préalable :
    pip install torch torchvision scikit-learn --break-system-packages

Usage :
    python train_cloud_classifier.py --data_dir /chemin/vers/CCSN
"""

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataloaders(data_dir: str, batch_size: int, val_split: float):
    """Charge le dataset depuis un dossier structuré par classe, avec augmentation à l'entraînement."""
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = datasets.ImageFolder(data_dir, transform=train_transforms)
    class_names = full_dataset.classes

    n_val = int(len(full_dataset) * val_split)
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(full_dataset, [n_train, n_val])
    # Le set de validation ne doit pas subir l'augmentation prévue pour l'entraînement
    val_set.dataset = datasets.ImageFolder(data_dir, transform=eval_transforms)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, class_names


def build_model(num_classes: int):
    """Charge un ResNet50 pré-entraîné et remplace la dernière couche pour nos classes de nuages."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    for param in model.parameters():
        param.requires_grad = False  # on gèle le corps du réseau au départ
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


def run_epoch(model, loader, criterion, optimizer=None):
    """Exécute une époque d'entraînement (si optimizer fourni) ou d'évaluation."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    torch.set_grad_enabled(is_train)
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        if is_train:
            optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        if is_train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Dossier CCSN avec un sous-dossier par classe")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--unfreeze_after", type=int, default=5,
                         help="Dégèle tout le réseau après ce nombre d'époques (fine-tuning complet)")
    parser.add_argument("--output", default="cloud_model.pth")
    args = parser.parse_args()

    print(f"Appareil utilisé : {DEVICE}")
    train_loader, val_loader, class_names = build_dataloaders(args.data_dir, args.batch_size, args.val_split)
    print(f"Classes détectées ({len(class_names)}) : {class_names}")

    model = build_model(len(class_names))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    best_acc, best_weights = 0.0, copy.deepcopy(model.state_dict())

    for epoch in range(1, args.epochs + 1):
        if epoch == args.unfreeze_after:
            print("Dégel complet du réseau pour fine-tuning...")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr / 10)

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None)

        print(f"Époque {epoch}/{args.epochs} — "
              f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.3f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    torch.save({"model_state": model.state_dict(), "class_names": class_names}, args.output)
    with open(Path(args.output).with_suffix(".classes.json"), "w") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    print(f"\nMeilleure précision de validation : {best_acc:.3f}")
    print(f"Modèle sauvegardé dans : {args.output}")


if __name__ == "__main__":
    main()