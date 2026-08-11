
# %%
from PIL import Image
import numpy as np
import os
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import random
import shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import glob
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.transforms import v2

HOME_DIR = '/home/itz-amethyst/dev/AI_Space/projects/DL/ViT/data/'
dataset_path = HOME_DIR + '/tom_and_jerry/'
for directory,sub_directory,files in os.walk(Path(dataset_path)):
    print(f"The Directory '{directory}' has {len(sub_directory)} sub-directories and {len(files)} files in it.")
print(os.listdir(dataset_path))


# %%

if torch.cuda.is_available():
    device = torch.device('cuda')
    print("✅ Setting Device as CUDA...")
elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
    print("🫡 Device is set is MPS...")
    device = torch.device('mps')
else:
    print("No accelerator available 🥺 ...using CPU for this task...")

# %%
train_path = 'data/tom_and_jerry/train'
test_path = 'data/tom_and_jerry/test'
subset_directory = 'data/tom_and_jerry/subset'
# division_percentage = 0.9
for folder in os.listdir(dataset_path):
    print(f"[INFO] working on folder : {folder}")
    total_len = len(os.listdir(dataset_path+'/'+folder))
    train_len = int(0.9 * total_len)
    test_len = int(0.1 * total_len)
    print(f"Total Len : {total_len} \nTrain Len : {train_len} \nTest Len : {test_len}")
    x = random.sample(os.listdir(dataset_path+'/'+folder),train_len)
    # print(x)
    print(len(x),len(set(x)))
    os.makedirs(f"{train_path}/{folder}",exist_ok=True)
    os.makedirs(f"{test_path}/{folder}",exist_ok=True)
    os.makedirs(f"{subset_directory}/train/{folder}",exist_ok=True)
    os.makedirs(f"{subset_directory}/test/{folder}",exist_ok=True)
    # moving to train
    print("[INFO] Moving data to Train Folder")
    for images in x:
        shutil.move(f"{dataset_path}/{folder}/{images}",f"{train_path}/{folder}")

    # moving the remaining to test
    print("[INFO] Moving data to Test path")
    for images in os.listdir(dataset_path+'/'+folder):
        shutil.move(f"{dataset_path}/{folder}/{images}",f"{test_path}/{folder}")
    
    #copying to small subset folder for purpose of testing the model at initial phase
    print("creating small sample size for test training")
    
    subset_sample_size = 100
    x = random.sample(os.listdir(f"{train_path}/{folder}"),subset_sample_size)
    for ix in range(len(x)):
        if ix < 90:
            # to train_subset
            shutil.copy(src=f"{train_path}/{folder}/{x[ix]}",dst=f"{subset_directory}/train/{folder}")
        else:
            shutil.copy(src=f"{train_path}/{folder}/{x[ix]}",dst=f"{subset_directory}/test/{folder}")
            # to test_subset

    print("="*30)


# %%
train_path = 'data/tom_and_jerry/train'
test_path = 'data/tom_and_jerry/test'

# below subset directory for smaller dataset
subset_directory = 'data/tom_and_jerry/subset'


# below is for actual ful dataset

# subset_directory = 'dataset_path/tom_and_jerry'


train_subset = subset_directory + '/train'
test_subset = subset_directory + '/test'
print(train_subset)
images_path = glob.glob(train_subset+'/*/*.jpg')
print('tried new: ',Path(images_path[0]).parent.name)
fig = plt.figure(figsize=(9,9))
col = 3
row = 3
images = random.sample(images_path,col*row)

for i in range(1,row*col+1):
    fig.add_subplot(row,col,i)
    plt.imshow(Image.open(images[i-1]))
    name = str(Path(images[i-1]).parent).split('/')[-1]
    print(name)
    plt.title(name)
    plt.axis(False)
    

# %%
class TomAndJerryDataset(Dataset):
    def __init__(self,dataset_path,transform=None, target_transform=None):
        super().__init__()
        self.transformation = transform

        self.target_transform = target_transform
        self.classes = os.listdir(dataset_path)
        self.class_to_index = {self.classes[ix]:ix for ix in range(len(self.classes))}
        self.index_to_class = {ix:self.classes[ix] for ix in range(len(self.classes))}
        self.images = glob.glob(dataset_path+'/*/*.jpg')
        self.dataset_path = dataset_path
        self.to_tensor = v2.ToTensor()
        # print(self.images[0])


    def __len__(self,):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        image = Image.open(image).convert('RGB')
        
        # label = str(Path(self.images[index]).parent).split('/')[-1]
        label = Path(self.images[index]).parent.name
        # print(label)
        # print(np.array(image).shape)
        # plt.imshow(image)

        if self.transformation is not None:
            image = self.transformation(image)
        else:
            image = self.to_tensor(image)

        
        label = self.class_to_index[label]
        if self.target_transform:
            label = self.target_transform(label)
        # plt.imshow(image)
        
        return image,label
    

transform = v2.Compose([
    v2.Resize((224,224)),
    v2.RandomVerticalFlip(p=0.34),
    v2.ToTensor()

])

# %%
print(os.cpu_count())
train_dataset = TomAndJerryDataset(train_subset,transform)
test_dataset = TomAndJerryDataset(test_subset,transform=transform)

train_data_loader = DataLoader(train_dataset,batch_size=32,shuffle=True)
test_data_loader = DataLoader(test_dataset,batch_size=32,shuffle=False)
train_dataset.class_to_index,train_dataset.index_to_class

# %%
image_train,label = train_dataset[359]
plt.imshow(image_train.permute(1,2,0)),label,image_train.shape
plt.show()

# %%
# Getting patches of image for visualization
image1 = image_train.permute(1, 2, 0)  # shape: (H, W, C)
PATCH_SIZE = 16

H, W, C = image1.shape
images_in_single_row = W // PATCH_SIZE
rows = H // PATCH_SIZE

fig = plt.figure(figsize=(8, 8))

for row in range(rows):
    for col in range(images_in_single_row):
        patch = image1[row*PATCH_SIZE:(row+1)*PATCH_SIZE,
                       col*PATCH_SIZE:(col+1)*PATCH_SIZE, :]

        ax = fig.add_subplot(rows, images_in_single_row, row*images_in_single_row + col + 1)
        ax.imshow(patch)
        ax.axis("off")

plt.show()

