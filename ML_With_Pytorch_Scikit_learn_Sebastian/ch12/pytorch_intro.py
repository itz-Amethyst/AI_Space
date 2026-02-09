# %%
from keras.src.utils.module_utils import torchvision
import pandas as pd
import numpy as np
from itertools import islice
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import os
from PIL import Image
import torch
import pathlib
import torchvision
import torchvision.transforms.v2 as transforms 

np.set_printoptions(precision=3)
a = [1, 2, 3]
b = np.array([4, 5, 6], dtype=np.int32)
t_a = torch.tensor(a)
t_b = torch.from_numpy(b)
print(t_a)
print(t_b)
t_ones = torch.ones(2, 3)
t_ones.shape
print(t_ones)

rand_tensor = torch.rand(2, 3)
print(rand_tensor)

t_a_new = t_a.to(torch.int64)
print(t_a_new.dtype)

# %%
t = torch.rand(3, 5)
t_tr = torch.transpose(t, 0, 1)
print(t.shape, "----> ", t_tr.shape)

# Reshaping a tensor (for example, from a 1D vector to a 2D array):
t = torch.zeros(30)
t_reshape = t.reshape(5, 6)
print(t.shape, t_reshape.shape)
# Removing the unnecessary dimensions (dimensions that have size 1, which are not needed):
t = torch.zeros(1, 2, 1, 4, 1)
t_sqz = torch.squeeze(t, 2)  # to remove the third item from t
print(t.shape, t_sqz.shape)


# %%
torch.manual_seed(1)
t1 = 2 * torch.rand(5, 2) - 1
t2 = torch.normal(mean=0, std=1, size=(5, 2))
t3 = torch.multiply(t1, t2)
print(t3)
t4 = torch.mean(t1, axis=0)
print(t4)
t5 = torch.matmul(t1, torch.transpose(t2, 0, 1))
print(t5)
# Results in an array of size 2x2
t2_x_2 = torch.matmul(torch.transpose(t1, 0, 1), t2)
print(t2_x_2)

norm_t1 = torch.linalg.norm(t1, ord=2, dim=1)
print(norm_t1)

# %%
torch.manual_seed(1)
t = torch.rand(6)
print(t)
t_splits = torch.chunk(t, 3)
[item.numpy() for item in t_splits]

t = torch.rand(5)
print(t)
t_splits = torch.split(t, split_size_or_sections=[3, 2])
[item.numpy() for item in t_splits]

A = torch.ones(3)
B = torch.zeros(2)
C = torch.cat([A, B], axis=0)
print(C)

A = torch.ones(3)
B = torch.zeros(3)
C = torch.stack([A, B], axis=1)
print(C)

# %%
t = torch.arange(6, dtype=torch.float32)
data_loader = DataLoader(t, batch_size=3, drop_last=False)
for i, batch in enumerate(data_loader,1):
    print(f'Batch {i}', batch)

torch.manual_seed(1)
t_x = torch.rand([4,3], dtype=torch.float32)
t_y = torch.arange(4)

class JointDataset(Dataset):
    def __init__(self, x , y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self,idx):
        return self.x[idx], self.y[idx]

joint_datasets = JointDataset(t_x, t_y)
for example in joint_datasets:
    print(f'X: {example[0]}', f'  y: {example[1]}')


# %%
data_loader = DataLoader(dataset=joint_datasets, batch_size=2, shuffle=True)

for i, batch in enumerate(data_loader,1):
    print(f'Batch {i}','x:', batch[0], 'y:', batch[1])

for epoch in range(2):
    print(f'Epoch: {i+1}')
    for i, batch in enumerate(data_loader,1):
        print(f'Batch {i}','x:', batch[0], 'y:', batch[1])

# %%
imgdir_path = pathlib.Path('./ML_With_Pytorch_Scikit_learn_Sebastian/ch12/cat_dog_images')
file_list = sorted([str(path.relative_to(imgdir_path.parent)) for path in imgdir_path.glob("*.jpg")])
file_list = sorted([str(path) for path in imgdir_path.glob("*.jpg")])
print(file_list)

fig = plt.figure(figsize=(10,5))
for i, file in enumerate(file_list):
    img = Image.open(file)
    print("Image shape:", np.array(img).shape)
    ax = fig.add_subplot(2,3,i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(img)
    ax.set_title(os.path.basename(file), size=15)
plt.tight_layout()
plt.show()
labels = [1 if 'dog' in os.path.basename(file) else 0 for file in file_list]
print(labels)


# %%
class ImageDataset(Dataset):
    def __init__(self, file_list, labels, transform=None):
        self.file_list = file_list
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self,idx):
        img = Image.open(self.file_list[idx])
        if self.transform:
            img = self.transform(img)

        label = self.labels[idx]
        return img, label
img_height, img_width = 80, 120
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((img_height, img_width))
])
image_dataset = ImageDataset(file_list, labels, transform)
for file,label in image_dataset:
    print(file, label)

fig = plt.figure(figsize=(10,6))
for i, example in enumerate(image_dataset):
    ax = fig.add_subplot(2,3,i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(example[0].numpy().transpose((1,2,0)))
    ax.set_title(f'{example[1]}', size=15)

plt.tight_layout()
plt.show()

# %%
image_path = './ML_With_Pytorch_Scikit_learn_Sebastian/ch12'
celeba_dataset = torchvision.datasets.CelebA(
    image_path, split='train', target_type='attr', download=True
)
example = next(iter(celeba_dataset))
print(example)

fig = plt.figure(figsize=(12,8))
for i, (image, attributes) in islice(enumerate(celeba_dataset), 18):
    ax = fig.add_subplot(3, 6, i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(image)
    ax.set_title(f'{attributes[31]}', size=15)
plt.show()

# %%
mnist_dataset = torchvision.datasets.MNIST(image_path, 'train', download=True)
assert isinstance(mnist_dataset, torch.utils.data.Dataset)

fig = plt.figure(figsize=(15,6))
for i, (image, label) in islice(enumerate(mnist_dataset), 10):
    ax = fig.add_subplot(2, 5, i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(image, cmap='gray_r')
    ax.set_title(f'{label}', size=15)
plt.show()

