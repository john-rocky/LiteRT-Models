"""The Zapformer packs of TinyASR as fixed-window LiteRT graphs, and the two readers of the weights.

Rewritten from the inference path of train/zapformer_v10 (Apache-2.0, TelegramMessenger/TinyASR and
Xiaomi Corp.) with batch-first tensors, running sums as constant matrices and no data-dependent shapes.
"""
import glob
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file

import tzf


def swash(x):
    y = 4.0 * x - 1.0
    return 0.25 * (F.relu(y) + torch.log(1.0 + torch.exp(-torch.abs(y)))) - 0.08 * x - 0.07831542175


def lin(sd, k, bias=True):
    w = sd[k + ".weight"]
    m = nn.Linear(w.shape[1], w.shape[0], bias=bias)
    m.weight.data = w.clone()
    if bias:
        m.bias.data = sd[k + ".bias"].clone()
    return m


def const_lin(w):
    m = nn.Linear(w.shape[1], w.shape[0], bias=False)
    m.weight.data = w.clone().float()
    return m


def basis(t, nf=64, low=0.001):
    """Windowed sinusoids for the lags -(t-1)..t-1, one row each: 64 even parts, then 64 odd parts."""
    lf = torch.linspace(math.log(low), math.log(1 + low), nf, dtype=torch.float32)
    c = math.pi * (lf.exp() - low)
    c[0] = 0.0
    c = c.double()
    w = c[1:] - c[:-1]
    wl, wr = torch.cat((w[:1], w)), torch.cat((w, w[-1:]))
    x = torch.arange(-(t - 1), t, dtype=torch.double)[:, None]
    a, ar, al, x2, sf = c * x, (c - wr) * x, (c + wl) * x, x**2, 0.5 * (wl + wr)
    re = torch.where(x == 0, sf, (a.cos() - ar.cos()) / (wr * x2) + (a.cos() - al.cos()) / (wl * x2)) / sf
    im = torch.where(x == 0, 0.0, (a.sin() - ar.sin()) / (wr * x2) + (a.sin() - al.sin()) / (wl * x2)) / sf
    return torch.cat((re, im), 1)


class Past(nn.Module):
    """Mean over the past as one constant matrix, shared by every layer of the same length."""

    def __init__(self, t):
        super().__init__()
        n = torch.arange(1, t + 1, dtype=torch.double)
        self.sum = const_lin(torch.tril(torch.ones(t, t, dtype=torch.double)) / n[:, None])

    def forward(self, x):  # [1, c, t]
        return self.sum(x)


class Rms(nn.Module):
    def __init__(self, sd, k):
        super().__init__()
        self.scale, self.eps2 = float(sd[k + ".scale"]), max(float(sd[k + ".eps"]) ** 2, 1e-12)

    def forward(self, x):
        return x * (self.scale * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps2))


class Norm(nn.Module):
    """Causal sequence norm, written as a running mean so that no value grows with the length."""

    def __init__(self, sd, k, t):
        super().__init__()
        self.scale, self.offset = float(sd[k + ".scale"]), float(sd[k + ".offset"])
        bf, n = 100.0 * abs(float(sd[k + ".ballast_frames"])), torch.arange(1, t + 1, dtype=torch.double)
        self.register_buffer("part", (n / (bf + n)).float()[None, None])
        self.register_buffer("ballast", (bf * float(sd[k + ".ballast_rms"]) ** 2 / (bf + n)).float()[None, None])

    def forward(self, x, past):  # [1, t, c]
        s = past((x * x).mean(-1, keepdim=True).transpose(1, 2)) * self.part + self.ballast
        return x * (self.scale * torch.rsqrt(s) + self.offset).transpose(1, 2)


class Ffn(nn.Module):
    def __init__(self, sd, k):
        super().__init__()
        self.a, self.b = lin(sd, k + ".in_proj"), lin(sd, k + ".out_proj")

    def forward(self, x):
        x = self.a(x)
        return self.b(x * torch.sigmoid(x))


class Conv(nn.Module):
    def __init__(self, sd, k, t):
        super().__init__()
        self.a, self.b = lin(sd, k + ".in_proj"), lin(sd, k + ".out_proj")
        self.a.weight.data *= 3.0  # the training code scales the input
        w = sd[k + ".depthwise_conv.weight"]
        self.d, self.k = w.shape[0], w.shape[2]
        self.dw = nn.Conv2d(self.d, self.d, (1, self.k), groups=self.d, bias=False)
        self.dw.weight.data = w[:, :, None].clone()
        self.register_buffer("w", sd[k + ".weighted_mean.weights"].clone()[None, :, None])

    def forward(self, x, past):
        x = self.a(x).transpose(1, 2)
        x, g = x[:, : self.d], torch.sigmoid(x[:, self.d :])
        y = self.dw(F.pad(x, (self.k - 1, 0))[:, :, None])[:, :, 0] + past(x) * self.w
        y = (y * g).transpose(1, 2)
        return self.b(y * torch.sigmoid(y))


class Attn(nn.Module):
    def __init__(self, sd, k, t, h, qd, pd, vd):
        super().__init__()
        self.h, self.qd, self.pd, self.vd, self.t = h, qd, pd, vd, t
        self.norm = Rms(sd, k + ".in_norm")
        self.qkp, self.vg, self.out = lin(sd, k + ".qkp_in_proj"), lin(sd, k + ".vg_in_proj"), lin(sd, k + ".out_proj")
        rel = sd[k + ".rel_pos.weight"].double() @ basis(t).t()
        self.register_buffer("rel", rel.float().contiguous().clone()[None])  # [1, h, pd, 2t-1]; a permuted buffer is mixed up by the converter
        self.register_buffer("w", sd[k + ".weighted_mean.weights"].clone()[None, :, None])

    def split(self, x, d):
        return x.reshape(1, self.t, self.h, d).transpose(1, 2)

    def forward(self, xq, xv, bias, past):
        h, qd, vd, t = self.h, self.qd, self.vd, self.t
        y = self.qkp(self.norm(xq))
        q = self.split(y[..., : h * qd], qd) * qd**-0.5
        k = self.split(y[..., h * qd : 2 * h * qd], qd)
        p = self.split(y[..., 2 * h * qd :], self.pd)
        # row i of the relative scores starts at lag -i: shift by one column a row
        r = F.pad(p @ self.rel, (1, 0)).reshape(1, h, 2 * t, t)[:, :, 1:].reshape(1, h, t, 2 * t - 1)[..., :t]
        a = torch.softmax(q @ k.transpose(2, 3) + r + bias, -1)
        y = self.vg(xv)
        n = h * vd
        v = y[..., :n] * torch.sigmoid(y[..., n : 2 * n])
        w = (past(v.transpose(1, 2)) * self.w).transpose(1, 2)
        v = (a @ self.split(v, vd)).transpose(1, 2).reshape(1, t, n)
        return self.out((v + w) * torch.sigmoid(y[..., 2 * n :]))


class Layer(nn.Module):
    def __init__(self, sd, k, t, h, qd, pd, vd):
        super().__init__()
        self.ff1, self.attn = Ffn(sd, k + ".feed_forward1"), Attn(sd, k + ".self_attn", t, h, qd, pd, vd)
        self.has_conv = k + ".conv_module.in_proj.weight" in sd
        if self.has_conv:
            self.conv, self.ff2 = Conv(sd, k + ".conv_module", t), Ffn(sd, k + ".feed_forward2")
        self.norm = Norm(sd, k + ".norm", t)

    def forward(self, x, bias, past):
        y = x + self.ff1(x)
        y = y + self.attn(x, y, bias, past)
        if self.has_conv:
            y = y + self.conv(y, past)
            y = y + self.ff2(y)
        return torch.clamp(self.norm(x + 0.25 * (y - x), past), -5.0, 5.0)


class Stack(nn.Module):
    def __init__(self, sd, c, s, tc):
        super().__init__()
        k = f"encoder.encoders.{s}"
        self.ds, self.t = c[f"downsampling_factor.{s}"], tc // c[f"downsampling_factor.{s}"]
        w = sd[k + ".proj.weight"]
        w = w * (w.shape[1] ** -0.5 / 0.3)  # the training code scales this weight at run time
        self.down, self.up = const_lin(w), const_lin(w.t())
        self.inp = float(sd[k + ".input_scale"])
        self.res = [float(v) for v in sd[k + ".residual_scales"]]
        dims = [c[f"{n}.{s}"] for n in ("num_heads", "query_head_dim", "pos_head_dim", "value_head_dim")]
        self.layers = nn.ModuleList(Layer(sd, f"{k}.layers.{i}", self.t, *dims) for i in range(c[f"num_encoder_layers.{s}"]))

    def forward(self, x, bias, past):  # x [1, tc, d0]
        shape = x.shape
        x = x.reshape(1, self.t, -1)
        y = self.down(x)
        acc, y = self.res[0] * y, self.inp * y
        for i, m in enumerate(self.layers):
            y = m(y, bias, past)
            acc = acc + self.res[i + 1] * y
        return (x + self.up(acc)).reshape(shape)


class Encoder(nn.Module):
    """feats [1, 2 tc + 7, 80], mask [1, tc] (1 = sound, 0 = padding), lang [1, 16] one-hot -> [1, tc / 2, 512]."""

    def __init__(self, sd, c, tc):
        super().__init__()
        assert tc % max(c[f"downsampling_factor.{s}"] for s in range(c["n_stacks"])) == 0
        self.tc, e = tc, "encoder_embed."

        def conv(k, stride, pad):
            w = sd[e + k + ".weight"]
            m = nn.Conv2d(w.shape[1], w.shape[0], tuple(w.shape[2:]), stride, pad)
            m.weight.data, m.bias.data = w.clone(), sd[e + k + ".bias"].clone()
            return m

        self.c0, self.c1, self.c2 = conv("conv.0", 1, (0, 1)), conv("conv.3", 2, 0), conv("conv.5", (1, 2), 0)
        w = sd[e + "convnext.depthwise_conv.weight"]
        self.dw = nn.Conv2d(w.shape[0], w.shape[0], 7, 1, 3, groups=w.shape[0])
        self.dw.weight.data, self.dw.bias.data = w.clone(), sd[e + "convnext.depthwise_conv.bias"].clone()
        self.p1, self.p2 = conv("convnext.pointwise_conv1", 1, 0), conv("convnext.pointwise_conv2", 1, 0)
        self.out = lin(sd, e + "out")
        self.out.weight.data *= 0.15  # the training code scales the output
        self.out.bias.data *= 0.15
        self.lang = const_lin(sd["lang_embed.weight"].t())
        self.stacks = nn.ModuleList(Stack(sd, c, s, tc) for s in range(c["n_stacks"]))
        self.past = nn.ModuleDict({str(t): Past(t) for t in sorted({s.t for s in self.stacks})})
        self.norm, self.proj = Rms(sd, "encoder.out_norm"), lin(sd, "joiner.encoder_proj")

    def forward(self, x, mask, lang):
        x = swash(self.c2(swash(self.c1(swash(self.c0(x[:, None]))))))
        x = x * mask[:, None, :, None]
        x = x + self.p2(swash(self.p1(self.dw(x))))
        x = self.out(x.transpose(1, 2).reshape(1, self.tc, -1)) + self.lang(lang)[:, None]
        for s in self.stacks:
            m = mask.reshape(1, s.t, s.ds)[:, :, 0]
            x = s(x, (m[:, None, None] - 1.0) * 1000.0, self.past[str(s.t)])
        return self.proj(self.norm(x.reshape(1, self.tc // 2, -1)))


class Decoder(nn.Module):
    """ids [1, 6] int32 (oldest first, 0 before the start), lang [1, 16] one-hot -> [1, 512]."""

    def __init__(self, sd, c):
        super().__init__()
        e = sd["decoder.embedding.weight"]
        self.emb = nn.Embedding(*e.shape)
        self.emb.weight.data = e.clone()
        w = sd["decoder.conv.weight"]
        d, self.k1, self.k2 = w.shape[0], w.shape[2], c["dec_conv2_k"]
        assert self.k1 + self.k2 - 1 == c["context"]
        self.conv = nn.Conv2d(d, d, (1, self.k1), groups=d // w.shape[1], bias=False)
        self.conv.weight.data = w[:, :, None].clone()
        self.register_buffer("dw", sd["decoder.conv2_dw.weight"].clone().reshape(1, d, self.k2))
        self.register_buffer("db", sd["decoder.conv2_dw.bias"].clone()[None])
        self.a, self.b = lin(sd, "decoder.conv2_in"), lin(sd, "decoder.conv2_out", False)
        self.b.weight.data *= float(sd["decoder.conv2_gate.g"])
        self.h = d // 2
        self.lang = const_lin(sd["lang_dec.weight"].t())
        self.proj = lin(sd, "joiner.decoder_proj")

    def forward(self, ids, lang):
        x = F.relu(self.conv(self.emb(ids).transpose(1, 2)[:, :, None]))[:, :, 0]  # [1, d, k2]
        y = self.a((x * self.dw).sum(-1) + self.db)
        v, g = y[:, : self.h], y[:, self.h :]
        y = x[:, :, self.k2 - 1] + self.b(v * (g * torch.sigmoid(g)))
        return self.proj(y + self.lang(lang))


class Joiner(nn.Module):
    """enc [1, 512], dec [1, 512] -> token scores [1, vocab], duration scores [1, 5]."""

    def __init__(self, sd):
        super().__init__()
        self.tok, self.dur = lin(sd, "joiner.output_linear"), lin(sd, "joiner.duration_linear")

    def forward(self, e, d):
        h = torch.tanh(e + d)
        return self.tok(h), self.dur(h)


def from_checkpoint(folder):
    """(weights, settings, text settings, pieces) of a folder with the author's 32-bit checkpoint."""
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    sd = load_file(glob.glob(str(folder / "model*.safetensors"))[0], device="cpu")
    return {k: v.float() for k, v in sd.items()}, cfg["runtime_config"], cfg["text_config"], json.loads((folder / "tokens.json").read_text())


def from_tzf(path):
    """The same from the author's 4-bit file. The weights lie on its grid of 4 and 8 bits."""
    config, text, raw, pieces = tzf.read(path)
    sd = {}
    for k, v in raw.items():
        w = torch.from_numpy((v.floats() if isinstance(v, tzf.Codes) else v).copy()).float()
        if w.shape == (1,):
            w = w[0]
        if config.get("arch") and k.startswith("encoder.encoders.") and k.endswith(".proj.weight") and ".layers." not in k:
            w = w / (w.shape[1] ** -0.5 / 0.3)  # the file holds this weight already scaled
        sd[k] = w
    return sd, config, text, pieces
