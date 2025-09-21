import torch
import torch.nn as nn
import torch.nn.functional as F


def get_activation(act_fn: str):
    """Get activation function by name"""
    if act_fn == "silu":
        return nn.SiLU()
    elif act_fn == "relu":
        return nn.ReLU()
    elif act_fn == "gelu":
        return nn.GELU()
    elif act_fn == "swish":
        return nn.SiLU()
    elif act_fn == "leaky_relu":
        return nn.LeakyReLU()
    else:
        raise ValueError(f"Unknown activation function: {act_fn}")
    

class Attention(nn.Module):

    def __init__(
        self,
        dim,
        num_heads=4,
        dropout=0.1,
        attn_mask=None,
        is_causal=False,
        cross_attn: bool = False,
    ):

        # TODO fix it so it works even if number of key & query tokens is different

        super().__init__()

        assert (
            dim % num_heads == 0
        ), f"dim={dim} must be divisible by num_heads={num_heads}"

        self.num_heads = num_heads
        self.attn_mask = attn_mask
        self.is_causal = is_causal
        self.cross_attn = cross_attn
        self.dropout = dropout

        if cross_attn:
            self.encoder_kv = nn.Linear(dim, dim * 2)

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # only in PyTorch >= 2.0
        # very memory efficient, can handle longer context
        self.flash = hasattr(F, "scaled_dot_product_attention")

    def forward(self, x: torch.Tensor, encoder_out: torch.Tensor = None):

        B, T, D = x.shape
        head_dim = D // self.num_heads

        qkv = self.qkv(x)
        qkv = qkv.reshape(B, T, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, H, T, D/H)

        if encoder_out is not None:  # cross attention
            assert (
                self.cross_attn
            ), "you passed cross_attn as false but also passed encoder_out in the forward"

            Ne = encoder_out.shape[1]
            encoder_kv = (
                self.encoder_kv(encoder_out)
                .reshape(B, Ne, 2, self.num_heads, head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            k, v = encoder_kv.unbind(0)

        elif self.cross_attn:
            raise ValueError(
                "you passed cross_attn but didn't pass encoder_out in the forward"
            )

        if self.flash:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                self.attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.is_causal,
            )

        else:

            attn_bias = torch.zeros(T, T, dtype=q.dtype, device=q.device)
            if self.is_causal:
                assert self.attn_mask is None
                temp_mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril(diagonal=0)
                attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
                attn_bias.to(q.dtype)

            if self.attn_mask is not None:
                if self.attn_mask.dtype == torch.bool:
                    attn_bias.masked_fill_(self.attn_mask.logical_not(), float("-inf"))
                else:
                    attn_bias += self.attn_mask

            scale = head_dim**-0.5
            q = q * scale

            attn_scores = q @ k.transpose(-2, -1)  # (B, H, T, T)
            attn_scores += attn_bias
            attn_scores = F.softmax(attn_scores, dim=-1)
            attn_scores = F.dropout(attn_scores, p=self.dropout, training=self.training)
            out = attn_scores @ v  # (B, H, T, D/H)


        out = out.transpose(1, 2).reshape(B, T, D)  # (B, T, D)
        out = self.proj(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return out


class FeedForward(nn.Module):
    def __init__(self, args: dict):

        super().__init__()
        self.args = args
        self.f1 = nn.Sequential(
            nn.Linear(
                args["dim"], args["dim"] * args["ffn_dim_multiplier"], bias=args["bias"]
            ),
            get_activation(args["act_fn"]),
            nn.Linear(
                args["ffn_dim_multiplier"] * args["dim"], args["dim"], bias=args["bias"]
            ),
        )

    def forward(self, x):
        x = self.f1(x)
        x = F.dropout(x, self.args["dropout"], training=self.training)
        return x


class TransformerBlock(nn.Module):

    def __init__(self, args: dict):

        super().__init__()

        self.multiheadattention = Attention(
            args["dim"], args["n_heads"], args["dropout"], is_causal=True
        )
        self.feedforward = FeedForward(args)
        self.norm1 = nn.LayerNorm(args["dim"])
        self.norm2 = nn.LayerNorm(args["dim"])

    def forward(self, x):
        x = x + self.multiheadattention(self.norm1(x))
        x = x + self.feedforward(self.norm2(x))

        return x


class Transformer(nn.Module):

    def __init__(self, args: dict):

        super().__init__()

        self.args = args

        self.token_embedding_table = nn.Embedding(args["vocab_size"], args["dim"])
        self.pos_embedding_table = nn.Embedding(args["max_seq_len"], args["dim"])

        self.decoder_blocks = nn.ModuleList(
            [TransformerBlock(args) for _ in range(args["n_layers"])]
        )

        self.norm = nn.LayerNorm(args["dim"])
        self.out_proj = nn.Linear(args["dim"], args["vocab_size"], bias=False)

        # init all weights
        # self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.01)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.01)

        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, idx):

        _, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.pos_embedding_table(torch.arange(T, device=tok_emb.device))

        x = tok_emb + pos_emb

        for block in self.decoder_blocks:
            x = block(x)

        x = self.norm(x)
        x = self.out_proj(x)

        return x

    def generate(self, idx, max_tokens=100, padding_value=65):

        generated_tokens = []
        with torch.no_grad():
            for _ in range(max_tokens):

                idx = idx[:, -self.args["max_seq_len"] :]  # (B, max_seq_len)
                _, T = idx.shape

                tok_emb = self.token_embedding_table(idx)
                pos_emb = self.pos_embedding_table(
                    torch.arange(T, device=idx.device)
                )

                x = tok_emb + pos_emb

                # forward pass
                for block in self.decoder_blocks:
                    x = block(x)

                x = self.norm(x)
                x = self.out_proj(x)  # B, T, vocab_s

                x = F.softmax(x[:, -1, :], dim=-1)  # probs of last token
                chosen_token = x.argmax(-1)
                generated_tokens.append(chosen_token)

                idx = torch.cat((idx, chosen_token.unsqueeze(0)), dim=-1)

        return generated_tokens
