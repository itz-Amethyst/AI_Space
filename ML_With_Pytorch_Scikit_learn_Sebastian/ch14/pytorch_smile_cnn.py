# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

image_path = "./ch14/"

celeba_train_dataset = torchvision.datasets.CelebA(
    root=image_path, split="train", target_type="attr", download=True
)
celeba_valid_dataset = torchvision.datasets.CelebA(
    root=image_path, split="valid", target_type="attr", download=True
)
celeba_test_dataset = torchvision.datasets.CelebA(
    root=image_path, split="test", target_type="attr", download=True
)
print("Train set: ", len(celeba_train_dataset))
print("Validation set: ", len(celeba_valid_dataset))
print("Test set: ", len(celeba_test_dataset))

# %%
fig = plt.figure(figsize=(16, 8.5))
# 1: Cropping to a bounding box
ax = fig.add_subplot(2, 5, 1)
img, attr = celeba_train_dataset[0]
ax.set_title("Crop to a \n bounding-box", size=14)
ax.imshow(img)
ax = fig.add_subplot(2, 5, 6)
img_cropped = transforms.functional.crop(img, 50, 20, 128, 128)
ax.imshow(img_cropped)

# 2: flipping horizontally
ax = fig.add_subplot(2, 5, 2)
img, attr = celeba_train_dataset[1]
ax.set_title("Flip horizontally", size=14)
ax.imshow(img)
ax = fig.add_subplot(2, 5, 7)
img_flipped = transforms.functional.hflip(img)
ax.imshow(img_flipped)

## 3: adjust contrast
ax = fig.add_subplot(2, 5, 3)
img, attr = celeba_train_dataset[2]
ax.set_title("Adjust constrast", size=15)
ax.imshow(img)
ax = fig.add_subplot(2, 5, 8)
img_adj_contrast = transforms.functional.adjust_contrast(img, contrast_factor=2)
ax.imshow(img_adj_contrast)

## 4: adjust brightness
ax = fig.add_subplot(2, 5, 4)
img, attr = celeba_train_dataset[3]
ax.set_title("Adjust brightness", size=15)
ax.imshow(img)
ax = fig.add_subplot(2, 5, 9)
img_adj_brightness = transforms.functional.adjust_brightness(img, brightness_factor=1.3)
ax.imshow(img_adj_brightness)

## 5: cropping from image center
ax = fig.add_subplot(2, 5, 5)
img, attr = celeba_train_dataset[4]
ax.set_title("Center crop\nand resize", size=15)
ax.imshow(img)
ax = fig.add_subplot(2, 5, 10)
img_center_crop = transforms.functional.center_crop(img, [0.7 * 218, 0.7 * 178])
img_resized = transforms.functional.resize(img_center_crop, size=(218, 178))
ax.imshow(img_resized)
plt.show()

# %%
# select the 18 index feature which is the smile probability
get_smile = lambda attr: attr[18]

# Augmented data: This involves creating modified versions of existing data to increase dataset diversity
transform_train = transforms.Compose(
    [
        transforms.RandomCrop([178, 178]),
        transforms.RandomHorizontalFlip(),
        transforms.Resize([64, 64]),
        transforms.ToTensor(),
    ]
)
transform = transforms.Compose(
    [
        transforms.CenterCrop([178, 178]),
        transforms.Resize([64, 64]),
        transforms.ToTensor(),
    ]
)

celeba_train_dataset = torchvision.datasets.CelebA()
celeba_train_dataset = torchvision.datasets.CelebA(
    root=image_path,
    split="train",
    target_type="attr",
    download=False,
    transform=transform_train,
    target_transform=get_smile,
)
torch.manual_seed(1)
data_loader = DataLoader(celeba_train_dataset, batch_size=2)
fig = plt.figure(figsize=(15, 6))
num_epochs = 5
for j in range(num_epochs):
    img_batch, label_batch = next(iter(data_loader))
    img = img_batch[0]
    ax = fig.add_subplot(2, 5, j + 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Epoch {j}:", size=15)
    ax.imshow(img.permute(1, 2, 0))

    img = img_batch
    ax = fig.add_subplot(2, 5, j + 6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.imshow(img.permute(1, 2, 0))
plt.show()
celeba_valid_dataset = torchvision.datasets.CelebA(
    root=image_path,
    split="valid",
    target_type="attr",
    download=False,
    transform=transform,
    target_transform=get_smile,
)
celeba_test_dataset = torchvision.datasets.CelebA(
    root=image_path,
    split="test",
    target_type="attr",
    download=False,
    transform=transform,
    target_transform=get_smile,
)


# %%
celeba_train_dataset = Subset(celeba_train_dataset, torch.arange(16000))
celeba_valid_dataset = Subset(celeba_valid_dataset, torch.arange(1000))
print("Train set: ", len(celeba_train_dataset))
print("Validation set: ", len(celeba_valid_dataset))

batch_size = 32
torch.manual_seed(1)
train_dl = DataLoader(celeba_train_dataset, batch_size, shuffle=True)
valid_dl = DataLoader(celeba_valid_dataset, batch_size, shuffle=False)
test_dl = DataLoader(celeba_test_dataset, batch_size, shuffle=False)

# %%
model = nn.Sequential()
model.add_module(
    "conv1", nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
)
model.add_module("relu1", nn.ReLU())
model.add_module("pool1", nn.MaxPool2d(kernel_size=2))
model.add_module("dropout1", nn.Dropout2d(p=0.5))

model.add_module(
    "conv2", nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
)
model.add_module("relu2", nn.ReLU())
model.add_module("pool2", nn.MaxPool2d(kernel_size=2))
model.add_module("dropout2", nn.Dropout2d(p=0.5))

model.add_module(
    "conv3", nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
)
model.add_module("relu3", nn.ReLU())
model.add_module("pool3", nn.MaxPool2d(kernel_size=2))
model.add_module(
    "conv4", nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
)
model.add_module("relu4", nn.ReLU())

x = torch.ones((4, 3, 64, 64))
model(x).shape
# TO run avg on the shape and make it ([4, 256])
# Note: do not write AvgPool2d it's slower than mean approach !
# model.add_module('pool4', nn.AvgPool2d(kernel_size=8))


class GlobalAvgPool_With_Mean(nn.Module):
    def forward(self, x):
        return torch.mean(x.view(x.size(0), x.size(1), -1), dim=2)


model.add_module("gap", GlobalAvgPool_With_Mean())
model.add_module("flatten", nn.Flatten())
model(x).shape
model.add_module("fc", nn.Linear(256, 1))
model.add_module("sigmoid", nn.Sigmoid())
model(x).shape

loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# %%
def train(model, num_epochs, train_dl, valid_dl):
    loss_hist_train = [0] * num_epochs
    accuracy_hist_train = [0] * num_epochs
    loss_hist_valid = [0] * num_epochs
    accuracy_hist_valid = [0] * num_epochs

    for epoch in range(num_epochs):
        model.train()
        for x_batch, y_batch in train_dl:
            pred = model(x_batch)[:, 0]
            loss = loss_fn(pred, y_batch.float())
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            loss_hist_train[epoch] += loss.item() * y_batch.size(0)
            is_correct = ((pred >= 0.5).float() == y_batch).float()
            accuracy_hist_train[epoch] += is_correct.mean()
        loss_hist_train[epoch] /= len(train_dl.dataset)
        accuracy_hist_train[epoch] /= len(train_dl.datasets)
        model.eval()
        with torch.no_grad():
            for x_batch, y_batch in valid_dl:
                pred = model(x_batch)[:, 0]
                loss = loss_fn(pred, y_batch)
                loss_hist_valid[epoch] += loss.item() * y_batch.size(0)
                is_correct = ((pred >= 0.5).float() == y_batch).float()
                accuracy_hist_valid[epoch] += is_correct.mean()

        loss_hist_valid[epoch] /= len(valid_dl.dataset)
        accuracy_hist_valid[epoch] /= len(valid_dl.datasets)
        print(
            f"Epoch {epoch + 1} accuracy: {accuracy_hist_train[epoch]:.3f}, val accuracy: {accuracy_hist_valid[epoch]:.3f}"
        )
    return loss_hist_train, loss_hist_valid, accuracy_hist_train, accuracy_hist_valid


num_epochs = 30
hist = train(model, num_epochs, train_dl, valid_dl)


# %%
x_arr = np.arange(len(hist[0])) + 1
fig = plt.figure(figsize=(12, 4))
ax = fig.add_subplot(1, 2, 1)
ax.plot(x_arr, hist[0], "-o", label="Train Loss")
ax.plot(x_arr, hist[1], "-<", label="Validation Loss")
ax.legend(fontsize=15)
# For accuracy
ax = fig.add_subplot(1, 2, 2)
ax.plot(x_arr, hist[2], "-o", label="Train acc.")
ax.plot(x_arr, hist[3], "--<", label="Validation acc.")
ax.legend(fontsize=15)
ax.set_xlabel("Epoch", size=15)
ax.set_ylabel("Accuracy", size=15)
plt.show()


# %%
accuracy_test = 0
with torch.no_grad():
    for x_batch, y_batch in test_dl:
        pred = model(x_batch)[:, 0]
        is_correct = ((pred >= 0.5).float() == y_batch).float()
        accuracy_test += is_correct.mean()
accuracy_test /= len(test_dl.dataset)
print(f"Test accuracy: {accuracy_test:.3f}")

pred = model(x_batch)[:, 0] * 100
fig = plt.figure(figsize=(15, 7))
for j in range(10, 20):
    ax = fig.add_subplot(2, 5, j - 10 + 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.imshow(x_batch[j].permute(1, 2, 0))
    if y_batch[j] == 1:
        label = "Smile"
    else:
        label = "Not Smile"
    ax.text(
        0.5,
        -0.15,
        f"GT: {label:s}\nPr(Smile)={pred[j]:.0f}%",
        size=16,
        horizontalalignment="center",
        verticalalignment="center",
        transform=ax.transAxes,
    )
plt.show()
