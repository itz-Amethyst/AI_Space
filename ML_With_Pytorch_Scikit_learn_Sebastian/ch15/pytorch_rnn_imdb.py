# %%
import re
from datasets import load_dataset
from collections import Counter, OrderedDict
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torchtext.datasets import IMDB
from torch.utils.data.dataset import random_split
from ML_With_Pytorch_Scikit_learn_Sebastian.ch15.rnn import RNN


torch.manual_seed(1)
rnn_layer = nn.RNN(input_size=5, hidden_size=2, num_layers=1, batch_first=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

w_xh = rnn_layer.weight_ih_l0
w_hh = rnn_layer.weight_hh_l0
b_xh = rnn_layer.bias_ih_l0
b_hh = rnn_layer.bias_hh_l0
print("W_xh shape: ", w_xh.shape)
print("W_hh shape: ", w_hh.shape)
print("B_xh shape: ", b_xh.shape)
print("B_hh shape: ", b_hh.shape)

x_seq = torch.tensor([[1.0] * 5, [2.0] * 5, [3.0] * 5]).float()

output, hn = rnn_layer(torch.reshape(x_seq, (1, 3, 5)))
out_man = []
for t in range(3):
    xt = torch.reshape(x_seq[t], (1, 5))
    print(f"Time step {t} =>")
    print("  Input: ", xt.numpy())

    ht = torch.matmul(xt, torch.transpose(w_xh, 0, 1)) + b_hh
    print("  Hidden: ", ht.detach().numpy())

    if t > 0:
        prev_h = out_man[t - 1]
    else:
        prev_h = torch.zeros((ht.shape))
        ot = ht + torch.matmul(prev_h, torch.transpose(w_hh, 0, 1)) + b_hh
    ot = torch.tanh(ot)
    out_man.append(ot)
    print("  Output (manual) :", ot.detach().numpy())
    print("  RNN output :", output[:, t].detach().numpy())
    print()

# %%
full_dataset = load_dataset("imdb")
train_full = full_dataset['train']
test_dataset = full_dataset['test']

train_valid_split = train_full.train_test_split(test_size=5000, seed=1, shuffle=True)
train_dataset = train_valid_split['train']      # 20,000 examples
valid_dataset = train_valid_split['test']       # 5,000 examples

def tokenizer(text):
    text = re.sub('<[^>]*>', '', text)
    emoticons = re.findall(r'(?::|;|=)(?:-)?(?:\)|\(|D|P)', text.lower())
    text = re.sub(r'[\W]+', ' ', text.lower())
    text = text + ' ' + ' '.join(emoticons).replace('-', '')
    return text.split()

token_counts = Counter()
for example in train_dataset:
    tokens = tokenizer(example['text'])     
    token_counts.update(tokens)

print('Vocab-size:', len(token_counts))

# %%
# sorted_by_freq_tuples = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)
# ordered_dict = OrderedDict(sorted_by_freq_tuples)
# vocab = Vocab(ordered_dict)
# vocab.insert_token('<pad>', 0)
# vocab.insert_token('<unk>', 1) # Unknown (Not included tokens (like in validation) will be assigned the integer 1)
# vocab.set_default_index(1)



# %%
PAD_IDX = 0
UNK_IDX = 1
stoi = {'<pad>': PAD_IDX, '<unk>': UNK_IDX}
# most frequent first
for i, (token, _) in enumerate(token_counts.most_common(), start=2):
    stoi[token] = i
itos = {i: s for s, i in stoi.items()}


# %%
text_pipeline = lambda x: [stoi.get(token, UNK_IDX) for token in tokenizer(x)]
# label_pipeline= lambda x: 1. if x == 'pos' else 0

def collate_batch(batch):
    label_list, text_list, lengths = [], [], []
    for example in batch:
        _text = example['text']
        _label = example['label']
        # label_list.append(label_pipeline(_label))
        label_list.append(_label)
        processed_text = torch.tensor(text_pipeline(_text),dtype=torch.int64)
        text_list.append(processed_text)
        lengths.append(processed_text.size(0))
    label_list = torch.tensor(label_list, dtype=torch.float32)
    lengths = torch.tensor(lengths)
    padded_text_list = nn.utils.rnn.pad_sequence(text_list, batch_first=True)
    return padded_text_list.to(device), label_list.to(device), lengths.to(device)
## Take a small batch
dataloader = DataLoader(train_dataset, batch_size=4,shuffle=False, collate_fn=collate_batch)

# something is wrong here !
text_batch, label_batch, length_batch = next(iter(dataloader))
print(text_batch)
print(label_batch)
print(length_batch)

batch_size = 32
train_dl = DataLoader(train_dataset, batch_size=batch_size,shuffle=True, collate_fn=collate_batch)
valid_dl = DataLoader(valid_dataset, batch_size=batch_size,shuffle=False, collate_fn=collate_batch)
test_dl = DataLoader(test_dataset, batch_size=batch_size,shuffle=False, collate_fn=collate_batch)
text_batch, label_batch, length_batch = next(iter(train_dl))
print(text_batch)
print(label_batch)
print(length_batch)

# %%
embedding = nn.Embedding(num_embeddings=10, embedding_dim=3, padding_idx=0)
text_encoded_input = torch.LongTensor([[1,2,4,5], [4,3,2,0]])
print(embedding(text_encoded_input))

# %%
# vocab_size = len(vocab)
vocab_size = len(stoi)

embed_dim = 20
rnn_hidden_size = 64
fc_hidden_size = 64
model = RNN(vocab_size, embed_dim, rnn_hidden_size, fc_hidden_size)
model = model.to(device)
model
def train(dataloader):
    model.train()
    total_acc, total_loss = 0, 0
    for text_batch, label_batch, lengths in dataloader:
        optimizer.zero_grad()
        pred = model(text_batch, lengths)[:, 0]
        loss = loss_fn(pred, label_batch)
        loss.backward()
        optimizer.step()
        total_acc += ((pred >= 0.5).float() == label_batch).float().sum().item()
        total_loss += loss.item()*label_batch.size(0)
    return total_acc/len(dataloader.dataset), total_loss/len(dataloader.dataset)

def evaluate(dataloader):
    model.eval()
    total_acc, total_loss = 0, 0
    with torch.no_grad():
        for text_batch, label_batch, lengths in dataloader:
            pred = model(text_batch, lengths)[:, 0]
            loss = loss_fn(pred, label_batch)
            total_acc += ((pred>=0.5).float() == label_batch).float().sum().item()
            total_loss += loss.item()*label_batch.size(0)
    return total_acc/len(dataloader.dataset), total_loss/len(dataloader.dataset)

# %%
loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr =0.001)

train(train_dl)
for i , b, c in train_dl:
    print(i, b, c)
train_dl.dataset
num_epochs = 10
for epoch in range(num_epochs):
    acc_train, loss_train = train(train_dl)
    acc_valid, loss_valid = train(valid_dl)
    print(f'Epoch {epoch} accuracy: {acc_train:.4f} val_accuracy: {acc_valid:.4f}')

# %%
acc_test, _ = evaluate(test_dl)
print(f'test_accuracy: {acc_test:.4f}') 

torch.save(model.state_dict(), "./ch15/imdb_rnn.pt")
