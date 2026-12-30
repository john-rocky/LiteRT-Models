"""The Zipformer packs of TinyASR (English, Chinese, Hindi, German and others) as fixed-window LiteRT graphs.

Rewritten from the inference path of train/zipformer_v9a (Apache-2.0, TelegramMessenger/TinyASR and Xiaomi Corp.).
Same inputs and outputs as zapformer.py. Every length is a whole number of the slowest stack's frames, so no frame is
repeated, and the correction at the end of a sound is a small convolution over an end mark instead of an index.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from zapformer import const_lin, lin


def softplus(y):
    return F.relu(y) + torch.log(1.0 + torch.exp(-torch.abs(y)))


swoosh_l = lambda x: softplus(x - 4.0) - 0.08 * x - 0.035
swoosh_r = lambda x: softplus(x - 1.0) - 0.08 * x - 0.313261687


class BiasNorm(nn.Module):
    def __init__(self, sd, k):
        super().__init__()
        self.scale = math.exp(float(sd[k + ".log_scale"]))
        self.register_buffer("bias", sd[k + ".bias"].clone())

    def forward(self, x):
        y = x - self.bias
        return x * (self.scale * torch.rsqrt((y * y).mean(-1, keepdim=True)))


def positions(t, dim):
    x = torch.arange(-(t - 1), t, dtype=torch.float32)[:, None]
    n = 1 + torch.arange(dim // 2)
    c = dim**0.5
    a = (c * x.sign() * ((x.abs() + c).log() - math.log(c)) / (dim / (2.0 * math.pi))).atan()
    pe = torch.zeros(2 * t - 1, dim)
    pe[:, 0::2], pe[:, 1::2] = (a * n).cos(), (a * n).sin()
    pe[:, -1] = 1.0
    return pe


class Ffn(nn.Module):
    def __init__(self, sd, k):
        super().__init__()
        self.a, self.b = lin(sd, k + ".in_proj"), lin(sd, k + ".out_proj")

    def forward(self, x):
        return self.b(swoosh_l(self.a(x)))


class Scores(nn.Module):
    def __init__(self, sd, k, t, h, qd, pd, pos):
        super().__init__()
        self.t, self.h, self.qd, self.pd = t, h, qd, pd
        self.qkp = lin(sd, k + ".in_proj")
        rel = (pos @ sd[k + ".linear_pos.weight"].t()).reshape(2 * t - 1, h, pd).permute(1, 2, 0)
        self.register_buffer("rel", rel.contiguous().clone()[None])  # [1, h, pd, 2t-1]; a permuted buffer is mixed up by the converter

    def split(self, x, d):
        return x.reshape(1, self.t, self.h, d).transpose(1, 2)

    def forward(self, x, bias):
        h, qd, t = self.h, self.qd, self.t
        y = self.qkp(x)
        q, k = self.split(y[..., : h * qd], qd), self.split(y[..., h * qd : 2 * h * qd], qd)
        p = self.split(y[..., 2 * h * qd :], self.pd)
        r = F.pad(p @ self.rel, (1, 0)).reshape(1, h, 2 * t, t)[:, :, 1:].reshape(1, h, t, 2 * t - 1)[..., :t]
        return torch.softmax(q @ k.transpose(2, 3) + r + bias, -1)


class Mix(nn.Module):
    def __init__(self, sd, k, t, h):
        super().__init__()
        self.a, self.b, self.t, self.h = lin(sd, k + ".in_proj"), lin(sd, k + ".out_proj"), t, h

    def forward(self, x, w):
        v = self.a(x).reshape(1, self.t, self.h, -1).transpose(1, 2)
        return self.b((w @ v).transpose(1, 2).reshape(1, self.t, -1))


class Gated(nn.Module):
    def __init__(self, sd, k, t):
        super().__init__()
        self.a, self.b, self.t = lin(sd, k + ".in_proj"), lin(sd, k + ".out_proj"), t
        self.n = self.a.weight.shape[0] // 3

    def forward(self, x, w):  # w: the first head only
        y, n = self.a(x), self.n
        v = torch.tanh(y[..., :n]) * y[..., n : 2 * n]
        return self.b((w @ v[:, None])[:, 0] * y[..., 2 * n :])


class Conv(nn.Module):
    def __init__(self, sd, k, t):
        super().__init__()
        self.a, self.b = lin(sd, k + ".in_proj"), lin(sd, k + ".out_proj")
        d = k + ".depthwise_conv."
        w, both = sd[d + "chunkwise_conv.weight"], sd[d + "chunkwise_conv_scale"]
        self.d, self.k = w.shape[0], w.shape[2]
        assert t >= self.k
        self.wide = nn.Conv2d(self.d, self.d, (1, self.k), padding=(0, self.k // 2), groups=self.d)
        self.wide.weight.data, self.wide.bias.data = w[:, :, None].clone(), sd[d + "chunkwise_conv.bias"].clone()
        self.past = nn.Conv2d(self.d, self.d, (1, self.k // 2 + 1), groups=self.d)
        self.past.weight.data, self.past.bias.data = sd[d + "causal_conv.weight"][:, :, None].clone(), sd[d + "causal_conv.bias"].clone()
        self.register_buffer("left", F.pad(both[0], (0, t - self.k))[None, :, None] + 1.0)
        self.right = nn.Conv2d(1, self.d, (1, self.k), bias=False)
        self.right.weight.data = both[1].flip(1)[:, None, None].clone()

    def forward(self, x, mask, end):  # mask [1, 1, 1, t], end [1, 1, 1, t + k - 1]
        y = self.a(x).transpose(1, 2)[:, :, None]
        y = y[:, : self.d] * torch.sigmoid(y[:, self.d :]) * mask
        y = self.wide(y) * (self.left + self.right(end[..., : mask.shape[-1] + self.k - 1])) + self.past(F.pad(y, (self.k // 2, 0)))
        return self.b(swoosh_r(y[:, :, 0].transpose(1, 2)))


class Layer(nn.Module):
    def __init__(self, sd, k, t, h, qd, pd, pos):
        super().__init__()
        self.scores = Scores(sd, k + ".self_attn_weights", t, h, qd, pd, pos)
        self.f1, self.f2, self.f3 = (Ffn(sd, f"{k}.feed_forward{i}") for i in (1, 2, 3))
        self.s1, self.s2 = (Mix(sd, f"{k}.self_attn{i}", t, h) for i in (1, 2))
        self.c1, self.c2 = (Conv(sd, f"{k}.conv_module{i}", t) for i in (1, 2))
        self.na, self.norm = Gated(sd, k + ".nonlin_attention", t), BiasNorm(sd, k + ".norm")
        self.register_buffer("mid", sd[k + ".bypass_mid.bypass_scale"].clone())
        self.register_buffer("out", sd[k + ".bypass.bypass_scale"].clone())

    def forward(self, x0, bias, mask, end):
        w = self.scores(x0, bias)
        x = x0 + self.f1(x0)
        x = x + self.na(x, w[:, :1])
        x = x + self.s1(x, w)
        x = x + self.c1(x, mask, end)
        x = x + self.f2(x)
        x = x0 + (x - x0) * self.mid
        x = x + self.s2(x, w)
        x = x + self.c2(x, mask, end)
        x = x + self.f3(x)
        return x0 + (self.norm(x) - x0) * self.out


class Stack(nn.Module):
    def __init__(self, sd, c, s, tc):
        super().__init__()
        self.ds, self.dim = c[f"downsampling_factor.{s}"], c[f"encoder_dim.{s}"]
        self.t = tc // self.ds
        k = f"encoder.encoders.{s}" + (".encoder" if self.ds > 1 else "")
        dims = [c[f"{n}.{s}"] for n in ("num_heads", "query_head_dim", "pos_head_dim")]
        pos = positions(self.t, c["pos_dim"])
        self.layers = nn.ModuleList(Layer(sd, f"{k}.layers.{i}", self.t, *dims, pos) for i in range(c[f"num_encoder_layers.{s}"]))
        if self.ds > 1:
            self.register_buffer("w", torch.softmax(sd[f"encoder.encoders.{s}.downsample.bias"], 0)[None, None, :, None])
            self.register_buffer("mix", sd[f"encoder.encoders.{s}.out_combiner.bypass_scale"].clone())

    def forward(self, x, mask):  # x [1, tc, d], mask [1, tc]
        n = x.shape[-1]
        x = F.pad(x, (0, self.dim - n)) if n < self.dim else x[..., : self.dim]
        m = mask.reshape(1, self.t, self.ds)[:, :, 0][:, None, None]
        end = F.pad(m - F.pad(m[..., 1:], (0, 1)), (0, 30))
        y = x if self.ds == 1 else (x.reshape(1, self.t, self.ds, self.dim) * self.w).sum(2)
        for layer in self.layers:
            y = layer(y, (m - 1.0) * 1000.0, m, end)
        if self.ds == 1:
            return y
        y = torch.cat([y[:, :, None]] * self.ds, 2).reshape(1, -1, self.dim)
        return x + (y - x) * self.mix


class Encoder(nn.Module):
    """feats [1, 2 tc + 7, 80], mask [1, tc] (1 = sound, 0 = padding), lang [1, 16] one-hot -> [1, tc / 2, 512]."""

    def __init__(self, sd, c, tc):
        super().__init__()
        self.tc, e, n = tc, "encoder_embed.", c["n_stacks"]
        assert tc % max(c[f"downsampling_factor.{s}"] for s in range(n)) == 0

        def conv(k, stride, pad):
            w = sd[e + k + ".weight"]
            m = nn.Conv2d(w.shape[1], w.shape[0], tuple(w.shape[2:]), stride, pad)
            m.weight.data, m.bias.data = w.clone(), sd[e + k + ".bias"].clone()
            return m

        self.c0, self.c1, self.c2 = conv("conv.0", 1, (0, 1)), conv("conv.4", 2, 0), conv("conv.7", (1, 2), 0)
        w = sd[e + "convnext.depthwise_conv.weight"]
        self.dw = nn.Conv2d(w.shape[0], w.shape[0], 7, 1, 3, groups=w.shape[0])
        self.dw.weight.data, self.dw.bias.data = w.clone(), sd[e + "convnext.depthwise_conv.bias"].clone()
        self.p1, self.p2 = conv("convnext.pointwise_conv1", 1, 0), conv("convnext.pointwise_conv2", 1, 0)
        self.out, self.norm = lin(sd, e + "out"), BiasNorm(sd, e + "out_norm")
        self.lang = const_lin(sd["lang_embed.weight"].t())
        self.stacks = nn.ModuleList(Stack(sd, c, s, tc) for s in range(n))
        self.register_buffer("w", torch.softmax(sd["encoder.downsample_output.bias"], 0)[None, None, :, None])
        self.proj = lin(sd, "joiner.encoder_proj")

    def forward(self, x, mask, lang):
        x = swoosh_r(self.c2(swoosh_r(self.c1(swoosh_r(self.c0(x[:, None]))))))
        x = x * mask[:, None, :, None]
        x = x + self.p2(swoosh_l(self.p1(self.dw(x))))
        x = self.norm(self.out(x.transpose(1, 2).reshape(1, self.tc, -1))) + self.lang(lang)[:, None]
        outs = []
        for s in self.stacks:
            x = s(x, mask)
            outs.append(x)
        parts, d = [outs[-1]], self.stacks[-1].dim
        for s, y in reversed(list(zip(self.stacks, outs))[:-1]):
            if s.dim > d:
                parts.append(y[..., d : s.dim])
                d = s.dim
        x = torch.cat(parts, -1)
        return self.proj((x.reshape(1, self.tc // 2, 2, d) * self.w).sum(2))


class Decoder(nn.Module):
    """ids [1, 2] int32 (oldest first, 0 before the start), lang [1, 16] one-hot -> [1, 512].
    With a memory (most packs): also h, c [1, hidden] in and out; start from zeros."""

    def __init__(self, sd, c):
        super().__init__()
        e, w = sd["decoder.embedding.weight"], sd["decoder.conv.weight"]
        self.emb = nn.Embedding(*e.shape)
        self.emb.weight.data = e.clone()
        d = w.shape[0]
        self.conv = nn.Conv2d(d, d, (1, w.shape[2]), groups=d // w.shape[1], bias=False)
        self.conv.weight.data = w[:, :, None].clone()
        self.has_lang, self.memory = "lang_dec.weight" in sd, "decoder.lstm.weight_ih_l0" in sd
        if self.has_lang:
            self.lang = const_lin(sd["lang_dec.weight"].t())
        if self.memory:
            i, h = sd["decoder.lstm.weight_ih_l0"], sd["decoder.lstm.weight_hh_l0"]
            self.i, self.r, self.n = nn.Linear(i.shape[1], i.shape[0]), const_lin(h), h.shape[1]
            self.i.weight.data = i.clone()
            self.i.bias.data = sd["decoder.lstm.bias_ih_l0"] + sd["decoder.lstm.bias_hh_l0"]
            self.up = lin(sd, "decoder.lstm_proj", False)
            self.up.weight.data *= float(sd["decoder.lstm_gate_m.g"])
        self.proj = lin(sd, "joiner.decoder_proj")

    def forward(self, ids, lang, h=None, c=None):
        x = self.emb(ids)
        y = F.relu(self.conv(x.transpose(1, 2)[:, :, None]))[:, :, 0, 0]
        if self.memory:
            z, n = self.i(x[:, -1]) + self.r(h), self.n
            c = torch.sigmoid(z[:, n : 2 * n]) * c + torch.sigmoid(z[:, :n]) * torch.tanh(z[:, 2 * n : 3 * n])
            h = torch.sigmoid(z[:, 3 * n :]) * torch.tanh(c)
            y = y + self.up(h)
        y = self.proj(y + self.lang(lang) if self.has_lang else y + 0.0 * lang.sum())
        return (y, h, c) if self.memory else y


class Joiner(nn.Module):
    """enc [1, 512], dec [1, 512] -> token scores [1, vocab] and, in most packs, duration scores."""

    def __init__(self, sd):
        super().__init__()
        self.tok = lin(sd, "joiner.output_linear")
        self.dur = lin(sd, "joiner.duration_linear") if "joiner.duration_linear.weight" in sd else None

    def forward(self, e, d):
        h = torch.tanh(e + d)
        return self.tok(h) if self.dur is None else (self.tok(h), self.dur(h))
