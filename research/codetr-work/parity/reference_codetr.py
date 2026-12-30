"""Pure-PyTorch (no mmcv / mmdet / xformers) reference of the *inference path* of the original Co-DETR
(Sense-X/Co-DETR, config `co_dino_5scale_vit_large_coco`), written to mirror the original code line by line.
Parameter names are identical to the original checkpoint so `pytorch_model.pth` loads without any remapping.

Sources mirrored:
  - mmdet/models/backbones/vit.py            (ViT / Block / Attention / SwiGLU / rope / windowing)
  - mmdet/models/necks/sfp.py                (SFP)
  - projects/models/transformer.py           (CoDinoTransformer, DinoTransformerDecoder)
  - projects/models/co_dino_head.py          (CoDINOHead.forward)
  - projects/models/co_deformable_detr_head.py (_get_bboxes_single)
  - mmdet/models/utils/transformer.py + mmcv (MultiScaleDeformableAttention pytorch path, FFN, MHA wrapper)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


# ----------------------------------------------------------------------------- backbone
def rotate_half(x):
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).reshape(*x.shape[:-2], -1)


def _rope_freqs(H, W, dim=32, pt_seq_len=16, theta=10000):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    tH = torch.arange(H) / H * pt_seq_len
    tW = torch.arange(W) / W * pt_seq_len
    fH = torch.einsum("..., f -> ... f", tH, freqs).repeat_interleave(2, dim=-1)  # H, 32
    fW = torch.einsum("..., f -> ... f", tW, freqs).repeat_interleave(2, dim=-1)  # W, 32
    f = torch.cat((fH[:, None, :].expand(H, W, 32), fW[None, :, :].expand(H, W, 32)), dim=-1)
    return f.cos().view(-1, f.shape[-1]), f.sin().view(-1, f.shape[-1])


def get_rope(t, H, W):
    cos, sin = _rope_freqs(H, W)
    cos, sin = cos.to(t.device), sin.to(t.device)
    return t * cos + rotate_half(t) * sin


class VisionRotaryEmbeddingFast(nn.Module):
    def __init__(self, dim=32, pt_seq_len=16, ft_seq_len=24):
        super().__init__()
        cos, sin = _rope_freqs(ft_seq_len, ft_seq_len, dim=dim, pt_seq_len=pt_seq_len)
        self.register_buffer("freqs_cos", cos)
        self.register_buffer("freqs_sin", sin)

    def forward(self, t):
        return t * self.freqs_cos + rotate_half(t) * self.freqs_sin


class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        self.act = nn.SiLU()
        self.ffn_ln = nn.LayerNorm(hidden_features, eps=1e-6)
        self.w3 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.w3(self.ffn_ln(self.act(self.w1(x)) * self.w2(x)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads, rope=None):
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.rope = rope
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, H, W, C = x.shape
        x = x.view(B, -1, C)
        N = H * W
        q = F.linear(x, self.q_proj.weight, self.q_bias)
        k = F.linear(x, self.k_proj.weight, None)
        v = F.linear(x, self.v_proj.weight, self.v_bias)
        q = q.reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        if self.rope is not None:
            q = self.rope(q).type_as(v)
            k = self.rope(k).type_as(v)
        else:
            q = get_rope(q, H, W).type_as(v)
            k = get_rope(k, H, W).type_as(v)
        x = F.scaled_dot_product_attention(q, k, v)  # == xformers memory_efficient_attention (scale=head_dim**-0.5)
        x = x.transpose(1, 2).reshape(B, N, -1)
        return self.proj(x).view(B, H, W, C)


def window_partition(x, window_size):
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C), (Hp, Wp)


def window_unpartition(windows, window_size, pad_hw, hw):
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_abs_pos(abs_pos, has_cls_token, hw):
    h, w = hw
    if has_cls_token:
        abs_pos = abs_pos[:, 1:]
    size = int(math.sqrt(abs_pos.shape[1]))
    if size != h or size != w:
        new = F.interpolate(
            abs_pos.reshape(1, size, size, -1).permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False
        )
        return new.permute(0, 2, 3, 1)
    return abs_pos.reshape(1, h, w, -1)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_hidden, window_size, rope):
        super().__init__()
        eps = 1e-6
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = Attention(dim, num_heads, rope=rope)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = SwiGLU(dim, mlp_hidden)
        self.window_size = window_size

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, img_size=1536, pretrain_img_size=512, patch_size=16, embed_dim=1024, depth=24, num_heads=16,
                 window_size=24):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        n = (pretrain_img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        self.rope_win = VisionRotaryEmbeddingFast(dim=embed_dim // num_heads // 2, pt_seq_len=16, ft_seq_len=window_size)
        window_block_indexes = [i for g in range(0, 28, 4) for i in range(g, g + 3) if i < depth]
        self.window_block_indexes = window_block_indexes
        self.blocks = nn.ModuleList(
            Block(embed_dim, num_heads, int(embed_dim * 4 * 2 / 3),
                  window_size if i in window_block_indexes else 0,
                  self.rope_win if i in window_block_indexes else None)
            for i in range(depth)
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.patch_embed.proj(x).permute(0, 2, 3, 1)
        x = x + get_abs_pos(self.pos_embed, True, (x.shape[1], x.shape[2]))
        for blk in self.blocks:
            x = blk(x)
        return [self.out_norm(x).permute(0, 3, 1, 2).contiguous()]


# ----------------------------------------------------------------------------- neck
class ChannelsFirstLayerNorm(nn.Module):
    def __init__(self, n, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.bias = nn.Parameter(torch.zeros(n))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class SFP(nn.Module):
    def __init__(self, c=1024, out=256):
        super().__init__()
        LN, conv, gelu = ChannelsFirstLayerNorm, nn.Conv2d, nn.GELU
        self.p2 = nn.Sequential(
            nn.Upsample(scale_factor=2), conv(c, c // 2, 3, padding=1, bias=False), LN(c // 2), gelu(),
            nn.Upsample(scale_factor=2), conv(c // 2, c // 4, 3, padding=1, bias=False), LN(c // 4), gelu(),
            conv(c // 4, out, 1, bias=False), LN(out), gelu(), conv(out, out, 3, padding=1, bias=False), LN(out))
        self.p3 = nn.Sequential(
            nn.Upsample(scale_factor=2), conv(c, c // 2, 3, padding=1, bias=False), LN(c // 2), gelu(),
            conv(c // 2, out, 1, bias=False), LN(out), gelu(), conv(out, out, 3, padding=1, bias=False), LN(out))
        self.p4 = nn.Sequential(
            conv(c, out, 1, bias=False), LN(out), gelu(), conv(out, out, 3, padding=1, bias=False), LN(out))
        self.p5 = nn.Sequential(
            nn.MaxPool2d(3, 2, 1), conv(c, out, 1, bias=False), LN(out), gelu(),
            conv(out, out, 3, padding=1, bias=False), LN(out))
        self.p6 = nn.Sequential(
            nn.MaxPool2d(3, 2, 1), conv(c, c, 3, stride=2, padding=1, bias=False), LN(c), gelu(),
            conv(c, out, 1, bias=False), LN(out), gelu(), conv(out, out, 3, padding=1, bias=False), LN(out))

    def forward(self, inputs):
        x = inputs[0]
        return (self.p2(x), self.p3(x), self.p4(x), self.p5(x), self.p6(x))


# ----------------------------------------------------------------------------- transformer
def ms_deform_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights):
    bs, _, num_heads, embed_dims = value.shape
    _, num_queries, num_heads, num_levels, num_points, _ = sampling_locations.shape
    value_list = value.split([int(h) * int(w) for h, w in spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    out = []
    for level, (H, W) in enumerate(spatial_shapes):
        H, W = int(H), int(W)
        value_l = value_list[level].flatten(2).transpose(1, 2).reshape(bs * num_heads, embed_dims, H, W)
        grid_l = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        out.append(F.grid_sample(value_l, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False))
    attention_weights = attention_weights.transpose(1, 2).reshape(bs * num_heads, 1, num_queries, num_levels * num_points)
    output = (torch.stack(out, dim=-2).flatten(-2) * attention_weights).sum(-1).view(bs, num_heads * embed_dims, num_queries)
    return output.transpose(1, 2).contiguous()


class MultiScaleDeformableAttention(nn.Module):
    """mmcv MultiScaleDeformableAttention, batch_first=False, im2col_step irrelevant for the pytorch path."""

    def __init__(self, embed_dims=256, num_heads=8, num_levels=5, num_points=4):
        super().__init__()
        self.embed_dims, self.num_heads, self.num_levels, self.num_points = embed_dims, num_heads, num_levels, num_points
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

    def forward(self, query, value=None, query_pos=None, key_padding_mask=None, reference_points=None,
                spatial_shapes=None, **_):
        if value is None:
            value = query
        identity = query
        if query_pos is not None:
            query = query + query_pos
        query, value = query.permute(1, 0, 2), value.permute(1, 0, 2)
        bs, num_query, _ = query.shape
        num_value = value.shape[1]
        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)
        offsets = self.sampling_offsets(query).view(bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        aw = self.attention_weights(query).view(bs, num_query, self.num_heads, self.num_levels * self.num_points)
        aw = aw.softmax(-1).view(bs, num_query, self.num_heads, self.num_levels, self.num_points)
        if reference_points.shape[-1] == 2:
            normalizer = torch.stack([spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            loc = reference_points[:, :, None, :, None, :] + offsets / normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            loc = (reference_points[:, :, None, :, None, :2]
                   + offsets / self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5)
        else:
            raise ValueError
        out = ms_deform_attn_pytorch(value, spatial_shapes, loc, aw)
        out = self.output_proj(out).permute(1, 0, 2)
        return out + identity


class MHA(nn.Module):
    """mmcv MultiheadAttention wrapper (batch_first=False)."""

    def __init__(self, embed_dims=256, num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dims, num_heads)

    def forward(self, query, attn_mask=None, query_pos=None, **_):
        identity = query
        q = k = query + query_pos if query_pos is not None else query
        out = self.attn(q, k, value=query, attn_mask=attn_mask)[0]
        return identity + out


class FFN(nn.Module):
    def __init__(self, embed_dims=256, ffn_dims=2048):
        super().__init__()
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(embed_dims, ffn_dims), nn.ReLU(inplace=True), nn.Dropout(0.0)),
                                    nn.Linear(ffn_dims, embed_dims), nn.Dropout(0.0))

    def forward(self, x):
        return x + self.layers(x)


class EncoderLayer(nn.Module):  # ('self_attn', 'norm', 'ffn', 'norm')
    def __init__(self):
        super().__init__()
        self.attentions = nn.ModuleList([MultiScaleDeformableAttention()])
        self.ffns = nn.ModuleList([FFN()])
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(2)])

    def forward(self, query, query_pos, key_padding_mask, **kw):
        query = self.attentions[0](query, query_pos=query_pos, key_padding_mask=key_padding_mask, **kw)
        query = self.norms[0](query)
        query = self.ffns[0](query)
        return self.norms[1](query)


class DecoderLayer(nn.Module):  # ('self_attn', 'norm', 'cross_attn', 'norm', 'ffn', 'norm')
    def __init__(self):
        super().__init__()
        self.attentions = nn.ModuleList([MHA(), MultiScaleDeformableAttention()])
        self.ffns = nn.ModuleList([FFN()])
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(3)])

    def forward(self, query, value, query_pos, key_padding_mask, attn_mask=None, **kw):
        query = self.norms[0](self.attentions[0](query, attn_mask=attn_mask, query_pos=query_pos))
        query = self.norms[1](self.attentions[1](query, value=value, query_pos=query_pos,
                                                 key_padding_mask=key_padding_mask, **kw))
        return self.norms[2](self.ffns[0](query))


class Encoder(nn.Module):
    def __init__(self, n=6):
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(n))


def build_MLP(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def gen_sineembed_for_position(pos_tensor, pos_feat):
    scale = 2 * math.pi
    dim_t = torch.arange(pos_feat, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / pos_feat)
    outs = []
    for i in (1, 0, 2, 3):  # y, x, w, h
        e = pos_tensor[:, :, i] * scale
        p = e[:, :, None] / dim_t
        outs.append(torch.stack((p[:, :, 0::2].sin(), p[:, :, 1::2].cos()), dim=3).flatten(2))
    return torch.cat(outs, dim=2)


class Decoder(nn.Module):
    def __init__(self, n=6):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(n))
        self.ref_point_head = build_MLP(512, 256, 256)
        self.norm = nn.LayerNorm(256)

    def forward(self, query, value, reference_points, valid_ratios, reg_branches, key_padding_mask, attn_mask=None, **kw):
        output = query
        intermediate, inter_refs = [], [reference_points]
        for lid, layer in enumerate(self.layers):
            ref_in = reference_points[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[:, None]
            sine = gen_sineembed_for_position(ref_in[:, :, 0, :], 128)
            query_pos = self.ref_point_head(sine).permute(1, 0, 2)
            output = layer(output, value, query_pos, key_padding_mask, attn_mask=attn_mask, reference_points=ref_in, **kw)
            output = output.permute(1, 0, 2)
            tmp = reg_branches[lid](output)
            new_ref = (tmp + inverse_sigmoid(reference_points, eps=1e-3)).sigmoid()
            reference_points = new_ref.detach()
            output = output.permute(1, 0, 2)
            intermediate.append(self.norm(output))
            inter_refs.append(new_ref)
        return torch.stack(intermediate), torch.stack(inter_refs)


class CoDinoTransformer(nn.Module):
    def __init__(self, num_queries=1500, num_levels=5):
        super().__init__()
        self.num_queries = num_queries
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.level_embeds = nn.Parameter(torch.zeros(num_levels, 256))
        self.enc_output = nn.Linear(256, 256)
        self.enc_output_norm = nn.LayerNorm(256)
        self.query_embed = nn.Embedding(num_queries, 256)

    @staticmethod
    def get_valid_ratio(mask):
        _, H, W = mask.shape
        vh = torch.sum(~mask[:, :, 0], 1).float() / H
        vw = torch.sum(~mask[:, 0, :], 1).float() / W
        return torch.stack([vw, vh], -1)

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        out = []
        for lvl, (H, W) in enumerate(spatial_shapes):
            H, W = int(H), int(W)
            ry, rx = torch.meshgrid(torch.linspace(0.5, H - 0.5, H, device=device, dtype=valid_ratios.dtype),
                                    torch.linspace(0.5, W - 0.5, W, device=device, dtype=valid_ratios.dtype),
                                    indexing="ij")
            ry = ry.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H)
            rx = rx.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W)
            out.append(torch.stack((rx, ry), -1))
        ref = torch.cat(out, 1)
        return ref[:, :, None] * valid_ratios[:, None]

    def gen_encoder_output_proposals(self, memory, padding_mask, spatial_shapes):
        N, S, C = memory.shape
        proposals, cur = [], 0
        for lvl, (H, W) in enumerate(spatial_shapes):
            H, W = int(H), int(W)
            m = padding_mask[:, cur:cur + H * W].view(N, H, W, 1)
            valid_H = torch.sum(~m[:, :, 0, 0], 1)
            valid_W = torch.sum(~m[:, 0, :, 0], 1)
            gy, gx = torch.meshgrid(torch.linspace(0, H - 1, H, device=memory.device),
                                    torch.linspace(0, W - 1, W, device=memory.device), indexing="ij")
            grid = torch.cat([gx.unsqueeze(-1), gy.unsqueeze(-1)], -1)
            scale = torch.cat([valid_W.unsqueeze(-1), valid_H.unsqueeze(-1)], 1).view(N, 1, 1, 2)
            grid = (grid.unsqueeze(0).expand(N, -1, -1, -1) + 0.5) / scale
            wh = torch.ones_like(grid) * 0.05 * (2.0 ** lvl)
            proposals.append(torch.cat((grid, wh), -1).view(N, -1, 4))
            cur += H * W
        props = torch.cat(proposals, 1)
        valid = ((props > 0.01) & (props < 0.99)).all(-1, keepdim=True)
        props = torch.log(props / (1 - props))
        props = props.masked_fill(padding_mask.unsqueeze(-1), float("inf")).masked_fill(~valid, float("inf"))
        out = memory.masked_fill(padding_mask.unsqueeze(-1), 0.0).masked_fill(~valid, 0.0)
        return self.enc_output_norm(self.enc_output(out)), props

    def forward(self, mlvl_feats, mlvl_masks, mlvl_pos_embeds, reg_branches, cls_branches, return_debug=False):
        feat_f, mask_f, pos_f, shapes = [], [], [], []
        for lvl, (feat, mask, pos) in enumerate(zip(mlvl_feats, mlvl_masks, mlvl_pos_embeds)):
            bs, c, h, w = feat.shape
            shapes.append((h, w))
            feat_f.append(feat.flatten(2).transpose(1, 2))
            mask_f.append(mask.flatten(1))
            pos_f.append(pos.flatten(2).transpose(1, 2) + self.level_embeds[lvl].view(1, 1, -1))
        feat_f, mask_f, pos_f = torch.cat(feat_f, 1), torch.cat(mask_f, 1), torch.cat(pos_f, 1)
        spatial_shapes = torch.as_tensor(shapes, dtype=torch.long, device=feat_f.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in mlvl_masks], 1).to(feat_f.dtype)
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, feat_f.device)

        memory = feat_f.permute(1, 0, 2)
        pos_q = pos_f.permute(1, 0, 2)
        for layer in self.encoder.layers:
            memory = layer(memory, pos_q, mask_f, reference_points=reference_points, spatial_shapes=spatial_shapes,
                           level_start_index=level_start_index)
        memory = memory.permute(1, 0, 2)
        bs = memory.shape[0]

        output_memory, output_proposals = self.gen_encoder_output_proposals(memory, mask_f, spatial_shapes)
        enc_cls = cls_branches[6](output_memory)
        enc_coord_unact = reg_branches[6](output_memory) + output_proposals
        topk_idx = torch.topk(enc_cls.max(-1)[0], self.num_queries, dim=1)[1]
        topk_coords_unact = torch.gather(enc_coord_unact, 1, topk_idx.unsqueeze(-1).repeat(1, 1, 4)).detach()

        query = self.query_embed.weight[:, None, :].repeat(1, bs, 1).transpose(0, 1)
        reference_points = topk_coords_unact.sigmoid()
        query = query.permute(1, 0, 2)
        mem = memory.permute(1, 0, 2)
        inter_states, inter_refs = self.decoder(query, mem, reference_points, valid_ratios, reg_branches,
                                                mask_f, spatial_shapes=spatial_shapes,
                                                level_start_index=level_start_index)
        if return_debug:
            return inter_states, inter_refs, dict(memory=memory, enc_cls=enc_cls, topk_idx=topk_idx,
                                                  topk_coords=topk_coords_unact)
        return inter_states, inter_refs


class SinePositionalEncoding(nn.Module):
    def __init__(self, num_feats=128, temperature=20, scale=2 * math.pi, eps=1e-6):
        super().__init__()
        self.num_feats, self.temperature, self.scale, self.eps = num_feats, temperature, scale, eps

    def forward(self, mask):
        not_mask = ~mask
        y = not_mask.cumsum(1, dtype=torch.float32)
        x = not_mask.cumsum(2, dtype=torch.float32)
        y = y / (y[:, -1:, :] + self.eps) * self.scale
        x = x / (x[:, :, -1:] + self.eps) * self.scale
        dim_t = torch.arange(self.num_feats, dtype=torch.float32, device=mask.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_feats)
        px, py = x[:, :, :, None] / dim_t, y[:, :, :, None] / dim_t
        B, H, W = mask.shape
        px = torch.stack((px[:, :, :, 0::2].sin(), px[:, :, :, 1::2].cos()), dim=4).view(B, H, W, -1)
        py = torch.stack((py[:, :, :, 0::2].sin(), py[:, :, :, 1::2].cos()), dim=4).view(B, H, W, -1)
        return torch.cat((py, px), dim=3).permute(0, 3, 1, 2)


class CoDINOHead(nn.Module):
    def __init__(self, num_classes=80, num_queries=1500):
        super().__init__()
        self.num_classes = num_classes
        self.transformer = CoDinoTransformer(num_queries)
        self.cls_branches = nn.ModuleList(nn.Linear(256, num_classes) for _ in range(7))
        self.reg_branches = nn.ModuleList(
            nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4))
            for _ in range(7))
        self.positional_encoding = SinePositionalEncoding()

    def forward(self, mlvl_feats, pixel_mask, return_debug=False):
        """pixel_mask: (B, H_img, W_img) bool, True = padding."""
        masks, pos = [], []
        for feat in mlvl_feats:
            m = F.interpolate(pixel_mask[None].float(), size=feat.shape[-2:]).to(torch.bool).squeeze(0)
            masks.append(m)
            pos.append(self.positional_encoding(m))
        res = self.transformer(mlvl_feats, masks, pos, self.reg_branches, self.cls_branches, return_debug)
        hs, inter_refs = res[0].permute(0, 2, 1, 3), res[1]  # (layers, bs, nq, C)
        logits, coords = [], []
        for lvl in range(hs.shape[0]):
            ref = inverse_sigmoid(inter_refs[lvl], eps=1e-3)
            logits.append(self.cls_branches[lvl](hs[lvl]))
            coords.append((self.reg_branches[lvl](hs[lvl]) + ref).sigmoid())
        out = torch.stack(logits), torch.stack(coords)
        return (*out, res[2]) if return_debug else out


class CoDETRReference(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ViT()
        self.neck = SFP()
        self.query_head = CoDINOHead()

    @torch.no_grad()
    def forward(self, img, pixel_mask=None, return_debug=False):
        if pixel_mask is None:
            pixel_mask = torch.zeros(img.shape[0], *img.shape[-2:], dtype=torch.bool, device=img.device)
        feats = self.neck(self.backbone(img))
        return self.query_head(feats, pixel_mask, return_debug) + ((feats,) if return_debug else ())


@torch.no_grad()
def postprocess(logits, boxes, img_hw, max_per_img=1000, score_thr=0.0):
    """CoDINOHead._get_bboxes_single without NMS. logits (Q, C), boxes (Q, 4) cxcywh in [0,1]."""
    scores, idx = logits.sigmoid().view(-1).topk(max_per_img)
    labels = idx % logits.shape[1]
    b = boxes[idx // logits.shape[1]]
    keep = scores > score_thr
    scores, labels, b = scores[keep], labels[keep], b[keep]
    xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], -1)
    xyxy[:, 0::2] = (xyxy[:, 0::2] * img_hw[1]).clamp(0, img_hw[1])
    xyxy[:, 1::2] = (xyxy[:, 1::2] * img_hw[0]).clamp(0, img_hw[0])
    return xyxy, scores, labels


def load_original_checkpoint(model, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    sd = {k: v for k, v in sd.items() if not k.startswith("ema_")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    train_only = ("rpn_head.", "roi_head.", "bbox_head.", "query_head.label_embedding", "query_head.downsample",
                  "query_head.transformer.aux_pos_trans")
    bad = [k for k in unexpected if not k.startswith(train_only)]
    assert not missing and not bad, f"missing={missing} unexpected(non train-only)={bad}"
    return len(unexpected)
