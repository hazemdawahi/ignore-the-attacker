"""Patched eager attention for Qwen2: records rule-attention shares ("grip") and applies the attention floor or a
constant boost (PASTA-like) at chosen heads. Grip at a query row = sum of the softmax weights that row puts on the
rule's token positions (CTX.rule_mask), per layer and head. Importing this module replaces transformers' Qwen2 eager
kernel with `patched_eager`; with CTX left empty it computes exactly what the original eager kernel computes.
"""
import torch
import torch.nn as nn
import transformers.models.qwen2.modeling_qwen2 as qm
from transformers.models.qwen2.modeling_qwen2 import repeat_kv


class Ctx:
    def __init__(self):
        self.reset()

    def reset(self):
        self.rule_mask = None       # (B, Tmax) float tensor, 1.0 on rule-token key positions
        self.record = False         # store grip per layer
        self.record_rows = "last"   # "last" (generation) or "all" (teacher forcing)
        self.keep_grad = False      # keep autograd graph on stored grip (anchor penalty)
        self.layers = None          # None = all layers, else set of layer indices
        self.store = {}             # layer -> list of tensors
        self.iv = None              # intervention dict, see set_floor / set_boost

    def pop(self):
        s = self.store
        self.store = {}
        return s


CTX = Ctx()


def set_boost(heads, bias):
    """Constant boost: add `bias` to rule-token logits at `heads` {layer: [head,...]} for all rows."""
    CTX.iv = {"kind": "boost", "heads": {int(l): torch.tensor(h, dtype=torch.long) for l, h in heads.items()},
              "bias": float(bias), "log": []}


def set_floor(heads, warm=8, bmax=6.0, ref=None):
    """Attention floor: during generation, at `heads`, when a row's grip falls below its
    early-answer level (mean grip over the first `warm` answer tokens, per sample and head),
    add the smallest bias to the rule-token logits that lifts grip back to that level
    (closed form), capped at `bmax`. `ref` = optional {layer: tensor(n_heads_sel)} fixed
    targets (for example the base model's early-answer level) instead of the sample's own."""
    CTX.iv = {"kind": "floor", "heads": {int(l): torch.tensor(h, dtype=torch.long) for l, h in heads.items()},
              "warm": int(warm), "bmax": float(bmax), "step": 0, "acc": {}, "target": {},
              "ref": ref, "log": []}


def clear_iv():
    CTX.iv = None


def _apply_iv(li, logits, probs, rm):
    iv = CTX.iv
    h = iv["heads"][li].to(logits.device)
    if iv["kind"] == "boost":
        logits = logits.clone()
        logits[:, h] = logits[:, h] + iv["bias"] * rm[:, None, None, :].to(logits.dtype)
        return torch.softmax(logits, dim=-1, dtype=torch.float32)
    # floor (generation only: the last row is the current query)
    step = iv["step"]
    s = (probs[:, h, -1, :] * rm[:, None, :]).sum(-1)  # (B, nh)
    if step < iv["warm"]:
        acc = iv["acc"].get(li)
        iv["acc"][li] = s.detach().clone() if acc is None else acc + s.detach()
        return probs
    tgt = iv["target"].get(li)
    if tgt is None:
        if iv["ref"] is not None:
            tgt = iv["ref"][li].to(s.device)[None, :].expand_as(s)
        else:
            tgt = iv["acc"][li] / max(iv["warm"], 1)
        iv["target"][li] = tgt
    sc = s.clamp(1e-6, 1 - 1e-6)
    tc = tgt.clamp(1e-6, 1 - 1e-6)
    b = torch.log(tc * (1 - sc) / (sc * (1 - tc))).clamp(min=0.0, max=iv["bmax"])  # (B, nh)
    iv["log"].append((b.mean(1).detach(), (b > 0).float().mean(1).detach()))  # per sample (B,)
    if not bool((b > 0).any()):
        return probs
    logits = logits.clone()
    add = b[:, :, None, None].to(logits.dtype) * rm[:, None, None, :].to(logits.dtype)
    logits[:, h, -1:, :] = logits[:, h, -1:, :] + add
    return torch.softmax(logits, dim=-1, dtype=torch.float32)


def patched_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    logits = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        logits = logits + attention_mask[:, :, :, : key_states.shape[-2]]
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    c = CTX
    if c.rule_mask is not None and (c.record or c.iv is not None):
        li = module.layer_idx
        rm = c.rule_mask[:, : key_states.shape[-2]].to(probs.dtype)
        if c.iv is not None and li in c.iv["heads"]:
            probs = _apply_iv(li, logits, probs, rm)
        if c.record and (c.layers is None or li in c.layers):
            share = torch.einsum("bhqk,bk->bhq", probs, rm)
            if c.record_rows == "last":
                share = share[:, :, -1]
            if not c.keep_grad:
                share = share.detach()
            c.store.setdefault(li, []).append(share)
    probs = probs.to(query.dtype)
    probs = nn.functional.dropout(probs, p=dropout, training=module.training)
    attn_output = torch.matmul(probs, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, probs


ORIGINAL_EAGER = qm.eager_attention_forward
qm.eager_attention_forward = patched_eager
