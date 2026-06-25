from torchvision import transforms

# For training (Mendeley)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

# For validation / test (Mendeley)
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# For Kaggle (external dataset) — NO augmentation
kaggle_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
