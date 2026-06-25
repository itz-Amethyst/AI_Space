# %%
import numpy as np
import torch
import matplotlib.pyplot as plt
import scipy.signal
import torchvision
from torchvision import transforms
from torch.utils.data import Subset, DataLoader
import pandas as pd
import torch.nn as nn


def conv1d(x, w, p=0, s=1):
    w_rot = np.array(w[::-1])
    x_padded = np.array(x)
    if p > 0:
        zero_pad = np.zeros(shape=p)
        x_padded = np.concatenate([zero_pad, x_padded, zero_pad])
        res = []
        for i in range(0, int((len(x_padded) - len(w_rot))) + 1, s):
            res.append(np.sum(x_padded[i : i + w_rot.shape[0]] * w_rot))
        return np.array(res)


x = [1, 3, 2, 4, 5, 6, 1, 3]
w = [1, 0, 3, 1, 2]
print("Conv1d Implementation: ", conv1d(x, w, p=2, s=1))
print("Numpy result: ", np.convolve(x, w, mode="same"))
device = "cuda" if torch.cuda.is_available() else "cpu"

# %%


def conv2d(X, W, p=(0, 0), s=(1, 1)):
    W_rot = np.array(W)[::-1, ::-1]
    X_orig = np.array(X)
    n1 = X_orig.shape[0] + 2 * p[0]
    n2 = X_orig.shape[1] + 2 * p[1]
    X_padded = np.zeros(shape=(n1, n2))
    X_padded[p[0] : p[0] + X_orig.shape[0], p[1] : p[1] + X_orig.shape[1]] = X_orig
    res = []
    for i in range(0, int((X_padded.shape[0] - W_rot.shape[0]) / s[0]) + 1, s[0]):
        res.append([])
        for j in range(0, int((X_padded.shape[1] - W_rot.shape[1]) / s[1]) + 1, s[1]):
            X_sub = X_padded[i : i + W_rot.shape[0], j : j + W_rot.shape[1]]
            res[-1].append(np.sum(X_sub * W_rot))
    return np.array(res)


X = [[1, 3, 2, 4], [5, 6, 1, 3], [1, 2, 0, 2], [3, 4, 3, 2]]
W = [[1, 0, 3], [1, 2, 1], [0, 1, 1]]
print("Conv2d Implementation:\n", conv2d(X, W, p=(1, 1), s=(1, 1)))
print("SciPy Results:\n", scipy.signal.convolve2d(X, W, mode="same"))

# %%
loss_func = nn.BCELoss()
loss = loss_func(torch.tensor([0.9]), torch.tensor([1.0]))

conv_layer = nn.Conv2d(in_channels=3, out_channels=5, kernel_size=5)
linear_layer = nn.Linear(10, 16)
l2_lambda = 0.001

all_layers = [
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 1),
    nn.Sigmoid(),
]

model = nn.Sequential(*all_layers)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    weight_decay=l2_lambda,
)

# %%
## Binary Cross-entropy (Binary Tasks)
logits = torch.tensor(
    [0.8]
)  # this is the output of a layer (usually the last layer without activation function applied on it !)
probas = torch.sigmoid(
    logits
)  # After activation function is applied on it and gives the probability
target = torch.tensor([1.0])
bce_loss_fn = nn.BCELoss()  # This options is used mostly
bce_logits_loss_fn = nn.BCEWithLogitsLoss()
print(f"BCE (w Probab):  {bce_loss_fn(probas, target):.3f}")
print(f"BCE (w Logits):  {bce_logits_loss_fn(logits, target):.3f}")

# Categorical Cross-entropy (Classification or multiclass task)
logits = torch.tensor(
    [[1.5, 0.8, 2.1]]
)  # this is the output of a layer (usually the last layer without activation function applied on it !)
probas = torch.softmax(
    logits, dim=1
)  # After activation function is applied on it and gives the probability
target = torch.tensor([2])
cce_loss_fn = nn.NLLLoss()
cce_logits_loss_fn = nn.CrossEntropyLoss()
print(f"CCE (w Probab):  {cce_loss_fn(torch.log(probas), target):.3f}")
print(f"CCE (w Logits):  {cce_logits_loss_fn(logits, target):.3f}")


# %%
image_path = "./ML_With_Pytorch_Scikit_learn_Sebastian/ch14/"
transform = transforms.Compose([transforms.ToTensor()])
mnist_dataset = torchvision.datasets.MNIST(
    root=image_path, train=True, transform=transform, download=True
)
mnist_valid_dataset = Subset(mnist_dataset, torch.arange(10000))
mnist_train_dataset = Subset(mnist_dataset, torch.arange(10000, len(mnist_dataset)))
mnist_test_dataset = torchvision.datasets.MNIST(
    root=image_path, train=False, transform=transform, download=False
)
batch_size = 64
torch.manual_seed(1)
train_dl = DataLoader(mnist_train_dataset, batch_size, shuffle=True)
valid_dl = DataLoader(mnist_valid_dataset, batch_size, shuffle=False)

# %%
model = nn.Sequential()
model.add_module(
    "conv1", nn.Conv2d(in_channels=1, out_channels=32, kernel_size=5, padding=2)
)
model.add_module("relu1", nn.ReLU())
model.add_module("pool1", nn.MaxPool2d(kernel_size=2))

model.add_module(
    "conv2", nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
)
model.add_module("relu2", nn.ReLU())
model.add_module("pool2", nn.MaxPool2d(kernel_size=2))
x = torch.ones((4, 1, 28, 28))
model(x).shape

model.add_module("flatten", nn.Flatten())
model(x).shape
# Fully connected layers
model.add_module("fc1", nn.Linear(3136, 1024))
model.add_module("relu3", nn.ReLU())
model.add_module("dropout", nn.Dropout(p=0.5))
model.add_module("fc2", nn.Linear(1024, 10))
loss_fn = nn.CrossEntropyLoss()
model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# %%
def train(model, num_epochs, train_dl, valid_dl):
    loss_hist_train = [0.0] * num_epochs
    accuracy_hist_train = [0.0] * num_epochs
    loss_hist_valid = [0.0] * num_epochs
    accuracy_hist_valid = [0.0] * num_epochs

    for epoch in range(num_epochs):
        model.train()
        for x_batch, y_batch in train_dl:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            pred = model(x_batch)
            loss = loss_fn(pred, y_batch)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            loss_hist_train[epoch] += loss.item() * y_batch.size(0)
            is_correct = (torch.argmax(pred, dim=1) == y_batch).float()
            accuracy_hist_train[epoch] += is_correct.sum().item()

        loss_hist_train[epoch] /= len(train_dl.dataset)
        accuracy_hist_train[epoch] /= len(train_dl.dataset)

        # Validation
        model.eval()
        with torch.no_grad():
            for x_batch, y_batch in valid_dl:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                pred = model(x_batch)
                loss = loss_fn(pred, y_batch)

                loss_hist_valid[epoch] += loss.item() * y_batch.size(0)
                is_correct = (torch.argmax(pred, dim=1) == y_batch).float()
                accuracy_hist_valid[epoch] += is_correct.sum().item()

        loss_hist_valid[epoch] /= len(valid_dl.dataset)
        accuracy_hist_valid[epoch] /= len(valid_dl.dataset)

        print(
            f"Epoch {epoch + 1:2d} | "
            f"Train Acc: {accuracy_hist_train[epoch]:.4f} | "
            f"Val Acc: {accuracy_hist_valid[epoch]:.4f}"
        )

    return loss_hist_train, loss_hist_valid, accuracy_hist_train, accuracy_hist_valid


num_epochs = 20
model = model.to(device)
hist = train(model, num_epochs, train_dl, valid_dl)


# %%
# For Loss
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
pred = model(mnist_test_dataset.data.unsqueeze(1) / 255.)
is_correct = (torch.argmax(pred, dim=1) == mnist_test_dataset.targets).float()
print(f'Test accuracy: {is_correct.mean():.3f}')

fig = plt.figure(figsize=(12,4))
for i in range(12):
    ax = fig.add_subplot(2, 6, i +1)
    ax.set_xticks([]); ax.set_yticklabels([])
    img = mnist_test_dataset[i][0][0,:,:]
    pred = model(img.unsqueeze(0).unsqueeze(1))
    y_pred = torch.argmax(pred)
    ax.imshow(img, cmap='gray_r')
    ax.text(0.9, 0.1, y_pred.item(), size=15, color='blue', horizontalalignments='center', verticalaligments='center', transform=ax.transAxes)

# Later add a visualization just like above to see false predicted numbers
wrong_imgs = []
wrong_preds = []
wrong_labels = []

fig = plt.figure(figsize=(12,4))
for i in range(len(mnist_test_dataset)):
    img, label = mnist_test_dataset[i]
    img = img[0, :, :]
    pred = model(img.unsqueeze(0).unsqueeze(1))
    y_pred = torch.argmax(pred).item()
    if y_pred != label:
        i = 0
        wrong_imgs.append(img)
        wrong_preds.append(y_pred)
        wrong_labels.append(label)

        ax = fig.add_subplot(2, 6, i + 1)
        ax.set_xticks([])
        ax.set_yticks([])
        
        ax.imshow(wrong_imgs[i], cmap='gray_r')
        ax.text(
            0.5, 0.1,
            f"P:{wrong_preds[i]} / T:{wrong_labels[i]}",
            size=12,
            color='red',
            horizontalalignment='center',
            verticalalignment='center',
            transform=ax.transAxes
        )
        i +=1
        if i == 12:
            break

