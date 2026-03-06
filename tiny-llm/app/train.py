import requests
import tiktoken
import torch

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = requests.get(url).text

chars = sorted(list(set(text)))
vocab_size = len(chars)

print("".join(chars))
print(vocab_size)

# create a ampping form cahracters to integers

stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}

encode = lambda s:[stoi[c] for c in s]  # taken a string outputs a list of integers
decode = lambda l: "".join(itos[i] for i in l) # take a list of integers outputs a string

print(encode("hii there"))
print(decode(encode("hii there")))

# enc = tiktoken.get_encoding("gpt2")

# print(enc.encode("hii there"))

data = torch.tensor(encode(text), dtype = torch.long)
print(data.shape, data.dtype)
# print(data[:1000])

# lets now split the data into train and validation sets 

n = int (0.9 * len(data)) # taking 90% of data for training 
train_data = data[:n]
val_data = data[n:]

block_size = 8
train_data[:block_size+1]

x = train_data[:block_size]
y = train_data[1:block_size+1]

for t in range(block_size):
    context = x[:t+1]
    target = y[t]
    print(f"when input is {context} target is {target}")
    
torch.manual_seed(1337)

batch_size = 4 #how many independent seq will process in parllel

def get_batch(split):
    data = train_data if split == "train" else val_data  #which data to pick 
    ix = torch.randint(len(data)- block_size, ( batch_size,))
    x = torch.stack( [data[i:i+block_size ] for i in ix ])
    y = torch.stack( [data[i+1:i+block_size+1 ] for i in ix] )
    return x,y


xb, yb = get_batch('train')
print('inputs')
print(xb.shape)
print(xb)
print('targets')
print(yb.shape)
print(yb)

