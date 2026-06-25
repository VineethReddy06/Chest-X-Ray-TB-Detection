from torchvision import datasets
import numpy as np

mendeley = datasets.ImageFolder("./Data/Mendeley")
kaggle   = datasets.ImageFolder("./Data/Kaggle")

m_counts = np.bincount(mendeley.targets)
k_counts = np.bincount(kaggle.targets)

print(f"Mendeley → Normal: {m_counts[0]}, Tuberculosis: {m_counts[1]}")
print(f"Kaggle   → Normal: {k_counts[0]}, Tuberculosis: {k_counts[1]}")