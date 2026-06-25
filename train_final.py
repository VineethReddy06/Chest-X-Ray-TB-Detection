import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torchvision.models import DenseNet121_Weights
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import Counter

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomAffine(0, shear=10, scale=(0.8,1.2)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize((160,160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])
    train_data = datasets.ImageFolder("dataset/train", transform=train_transform)
    train_loader = DataLoader(train_data, batch_size=16, shuffle=True, num_workers=0)

    labels = [label for _, label in train_data]
    count = Counter(labels)

    weight_0 = 1.0 / count[0]
    weight_1 = 1.0 / count[1]

    weights = torch.tensor([weight_0, weight_1]).to(device)

    model = models.densenet121(weights=DenseNet121_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = True

    model.classifier = nn.Linear(model.classifier.in_features, 2)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    epochs = 10

    for epoch in range(epochs):
        model.train()
        
        running_loss = 0

        for images, labels in tqdm(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), "tb_cross_improved.pth")
    print("✅ Model saved as tb_cross_improved.pth")


if __name__ == "__main__":
    main()