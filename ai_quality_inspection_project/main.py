
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

device = "cuda" if torch.cuda.is_available() else "cpu"

# Transforms
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ==============================
# DATASET PATH
# ==============================
train_path = "dataset/train"
test_path = "dataset/test"


# Load dataset
train_dataset = ImageFolder(train_path, transform=transform)
print("Train classes:", train_dataset.classes)
test_dataset = ImageFolder("dataset/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)



# Load model
resnet = models.resnet18(weights=None)
resnet.load_state_dict(torch.load("resnet18-f37072fd.pth", map_location=device))

feature_extractor = nn.Sequential(*list(resnet.children())[:-1]).to(device)
feature_extractor.eval()


# Feature extraction
def extract_features(loader):
    features, labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            out = feature_extractor(imgs)
            out = out.view(out.size(0), -1)
            features.append(out.cpu().numpy())
            labels.extend(lbls.numpy())
    return np.vstack(features), np.array(labels)

train_features, train_labels = extract_features(train_loader)
test_features, test_labels = extract_features(test_loader)

train_features = normalize(train_features)
test_features = normalize(test_features)


# NOW save
np.save("train_features.npy", train_features)

# KNN
knn = NearestNeighbors(n_neighbors=5, metric="cosine")
knn.fit(train_features)

distances, _ = knn.kneighbors(test_features)
scores = distances.mean(axis=1)

threshold = np.percentile(scores, 90)
preds = (scores > threshold).astype(int)

print("Threshold:", threshold)
print(classification_report(test_labels, preds))
print("Confusion Matrix:", confusion_matrix(test_labels, preds))
print("ROC-AUC:", roc_auc_score(test_labels, scores))
