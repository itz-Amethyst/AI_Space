# %%
from mpmath.identification import transforms
import torchvision
import torchvision
import torch.nn as nn
import torch
import os
from Dive_into_DL.ch14.train_helper import train_func
from d2l import torch as d2l

device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
d2l.DATA_HUB['hotdog'] = (d2l.DATA_URL + 'hotdog.zip',
'fba480ffa8aa7e0febbb511d181409f899b9baa5')
data_dir = d2l.download_extract('hotdog')
# I'm guessing that the d2l.DATA_HUB[''] might contains some predefined datasets, first search them to see if there is a case that contains something simple rather than
# hot dog recognition, which contains two dataset folders, one: contains the target image and the second: contains non target images, if both of these criterias were prepared
# Then go with it instead use something else whether by downloading from torch vision or other ways to make this example to work

# %%
train_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'))
test_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'))

hotdogs = [train_imgs[i][0] for i in range(8)]
not_hotdogs = [train_imgs[-i - 1][0] for i in range(8)]
d2l.show_images(hotdogs + not_hotdogs, 2, 8, scale=1.4)

# %%
normalize = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomResizedCrop(224),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    normalize
])
test_augs = torchvision.transforms.Compose([
    torchvision.transforms.Resize([256, 256]),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    normalize
])

predefined_net = torchvision.models.resnet18(pretrained=True)
predefined_net, predefined_net.fc

finetune_net = torchvision.models.resnet18(pretrained=True)
finetune_net.fc = nn.Linear(finetune_net.fc.in_features, 2) # Yes / No
nn.init.xavier_uniform_(finetune_net.fc.weight)

# %%
def train_fine_tuning(net, learning_rate, device, batch_size=128, num_epochs=10, param_group= True ):
    train_iter = torch.utils.data.DataLoader(torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_augs), batch_size=batch_size, shuffle=True)
    test_iter = torch.utils.data.DataLoader(torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=test_augs), batch_size=batch_size)

    loss = nn.CrossEntropyLoss(reduction='none')
    # The param_group defines the stage when it's set to true it's the training phase and we multiply the learning rate by 10 in which it effects the last layer substantially
    # since it's structure needs to be changed, however when it's set to false, it's the testing phase and uses the normal defined learning rate

    if param_group:
        params_1x = [param for name, param in net.named_parameters() if name not in ['fc.weight', 'fc.bias']]
        trainer = torch.optim.SGD([{'params': params_1x}, {'params': net.fc.parameters(), 'lr': learning_rate * 10}], lr=learning_rate, weight_decay=0.001)

    else:
        trainer = torch.optim.SGD(net.parameters(), lr = learning_rate, weight_decay=0.001)
    train_func(net, train_iter, test_iter, loss, trainer, num_epochs, device)

# %%
# This uses the predefined weights of the resnet18
train_fine_tuning(finetune_net, 5e-5, device)

# %%
# This is the resnet18 architecture from scratch no pretrained weights
scratch_net = torchvision.models.resnet18()
scratch_net.fc = nn.Linear(scratch_net.fc.in_features, 2)
train_fine_tuning(scratch_net, 5e-4, param_group=False)
