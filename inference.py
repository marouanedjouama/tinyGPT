import torch
from transformer.model import Transformer
import numpy as np
import random
import os
import tiktoken
import pickle
from pathlib import Path


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


BASE_DIR = Path(__file__).resolve().parent
checkpoints_dir = os.path.join(BASE_DIR, "checkpoints")
if not os.path.isdir(checkpoints_dir):
    raise FileNotFoundError(f"Required directory not found: {checkpoints_dir}")


dataset = "shakespeare_char" # "shakespeare" or "shakespeare_char"
enc = tiktoken.get_encoding("gpt2")


checkpoint_path = os.path.join(checkpoints_dir, f"model_{dataset}.pth")
data_dir = os.path.join(BASE_DIR, "data")


checkpoint = torch.load(checkpoint_path)



# model hyperparams
args = checkpoint['args']
model = Transformer(args).to(device)
model.load_state_dict(checkpoint["ema_state_dict"])
model.eval()


with torch.no_grad():
    output = model.generate(torch.tensor([[0]], device=device), max_tokens=500)


# decoding tokens
if dataset == "shakespeer_char":

    meta_path = os.path.join(data_dir, dataset, "meta.pkl")

    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)

    chars = "".join([meta["itos"][i.detach().item()] for i in output])
    print(chars)

else:
    raise NotImplementedError("Decoding not implemented for this dataset")