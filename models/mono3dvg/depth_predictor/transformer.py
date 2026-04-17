import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class TransformerEncoder(nn.Module):

    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
###############################################################
    def forward(self, src, src_key_padding_mask, pos,text_depth=None):
        output = src

        for layer in self.layers:
            ##########################################################
            output = layer(output, src_key_padding_mask=src_key_padding_mask, pos=pos,text_depth=text_depth)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos
################################################
    def forward(self, src, src_key_padding_mask, pos,text_depth=None):
        q = k = self.with_pos_embed(src, pos)
        #####################################################
        if text_depth is None:
            src2 = self.self_attn(q, k, value=src, key_padding_mask=src_key_padding_mask)[0]
        else:
            text_depth,text_attention_mask=text_depth[0],text_depth[1]
            src2 = self.cross_attn(query=self.with_pos_embed(src.permute(1, 0, 2), pos.permute(1, 0, 2)).transpose(0, 1),
                            key=self.with_pos_embed(text_depth, torch.zeros_like(text_depth)).transpose(0, 1),
                            value=text_depth.transpose(0, 1),key_padding_mask=text_attention_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
