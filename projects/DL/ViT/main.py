import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import glob
from PIL import Image
from torchvision.transforms import v2
import os
from projects.DL.ViT.dataset import TomAndJerryDataset

from pathlib import Path
import numpy as np


# train_dataset = TomAndJerryDataset(dataset_path=train_path,
#                                                transform=train_transform)
# val_dataset = TomAndJerryDataset(dataset_path=val_path,
#                                             transform=val_transform)
# train_data_loader = DataLoader(train_dataset,
#                                 batch_size = cfg.batch_size,
#                                 shuffle = True)
# val_data_loader = DataLoader(val_dataset,
#                                 batch_size = cfg.batch_size,
#                                 shuffle = False)
