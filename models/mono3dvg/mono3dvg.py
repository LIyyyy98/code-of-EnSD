"""
Mono3DVG (https://github.com/ZhanYang-nwpu/Mono3DVG)
@ Paper: https://arxiv.org/pdf/2312.08022.pdf
@ Dataset: https://drive.google.com/drive/folders/1ICBv0SRbRIUnl_z8DVuH8lz7KQt580EI?usp=drive_link
"""

import torch
import torch.nn.functional as F
from torch import nn
import math
import copy
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from utils import box_ops
from utils.misc import (NestedTensor, nested_tensor_from_tensor_list,
                            accuracy, get_world_size, interpolate,
                            is_dist_avail_and_initialized, inverse_sigmoid)

from .backbone import build_backbone
from .matcher import build_matcher
from .mono3dvg_transformer import build_mono3dvg_trans
from .depth_predictor import DepthPredictor
from .depth_predictor.ddn_loss import DDNLoss
from lib.losses.focal_loss import sigmoid_focal_loss
import re
import numpy as np
from transformers import RobertaModel, RobertaTokenizerFast

from pytorch_pretrained_bert.modeling import BertModel
from pytorch_pretrained_bert import BertTokenizer
from math import sqrt
# class PhraseAttention(nn.Module):
#   def __init__(self, input_dim):
#     super(PhraseAttention, self).__init__()
#     # initialize pivot
#     self.fc = nn.Linear(input_dim, 1)
#
#     self.cross_attn = nn.MultiheadAttention(input_dim, 8, dropout=0.1)
#     self.norm = nn.LayerNorm(input_dim)
#     self.dropout = nn.Dropout(0.1)
#
#     self.linear1 = nn.Linear(input_dim, 2*input_dim)
#     self.activation = F.relu
#     self.dropout3 = nn.Dropout(0.1)
#     self.linear2 = nn.Linear(2*input_dim, input_dim)
#     self.dropout4 = nn.Dropout(0.1)
#     self.norm3 = nn.LayerNorm(input_dim)
#     self.query_pos = nn.Embedding(110, input_dim)
#   def forward_ffn(self, tgt):
#
#     tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
#     tgt = tgt + self.dropout4(tgt2)
#     tgt = self.norm3(tgt)
#     return tgt
#
#   @staticmethod
#   def with_pos_embed(tensor, pos):
#       return tensor if pos is None else tensor + pos
#   def forward(self, context, input_labels):
#     """
#     Inputs:
#     - context : Variable float (batch, seq_len, input_dim)
#     - embedded: Variable float (batch, seq_len, word_vec_size)
#     - input_labels: Variable long (batch, seq_len)
#     Outputs:
#     - attn    : Variable float (batch, seq_len)
#     - weighted_emb: Variable float (batch, word_vec_size)
#     """
#
#     bs, _, c =context.shape
#     query_pos = self.query_pos.weight
#     query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
#     tgt = torch.zeros_like(context)
#     tgt2 = self.cross_attn(query=self.with_pos_embed(tgt,query_pos).transpose(0, 1),
#                     key=context.transpose(0, 1),
#                     value=context.transpose(0, 1), key_padding_mask=input_labels)[0].transpose(0, 1)
#
#     tgt2=tgt+self.dropout(tgt2)
#     tgt = self.norm(tgt2)
#     tgt = self.forward_ffn(tgt)
#     return tgt

class CalculateAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask):
        attention = torch.matmul(Q, torch.transpose(K, -1, -2))
        # use mask
        _,hh,_,_ = attention.shape
        # print(2222222222222222222222,mask.shape)
        # print(333333333333333333333333,attention.shape)
        mask=mask.unsqueeze(1).unsqueeze(1).repeat(1,hh,110,1)
        # print(44444444444444444444444444,mask.shape)
        # print(mask)
        attention = attention.masked_fill_(mask, -1e9)
        attention = torch.softmax(attention / sqrt(Q.size(-1)), dim=-1)
        attention=torch.ones_like(attention)-attention
        attention = attention.masked_fill_(mask, -1e9)
        attention = torch.softmax(attention / sqrt(Q.size(-1)), dim=-1)
        attention = torch.matmul(attention, V)
        return attention

class Multi_CrossAttention(nn.Module):
    """
    forward时，第一个参数用于计算query，第二个参数用于计算key和value
    """

    def __init__(self, hidden_size, all_head_size, head_num):
        super().__init__()
        self.hidden_size = hidden_size  # 输入维度
        self.all_head_size = all_head_size  # 输出维度
        self.num_heads = head_num  # 注意头的数量
        self.h_size = all_head_size // head_num

        assert all_head_size % head_num == 0

        # W_Q,W_K,W_V (hidden_size,all_head_size)
        self.linear_q = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_k = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_v = nn.Linear(hidden_size, all_head_size, bias=False)
        self.linear_output = nn.Linear(all_head_size, hidden_size)

        # normalization
        self.norm = sqrt(all_head_size)

    def print(self):
        print(self.hidden_size, self.all_head_size)
        print(self.linear_k, self.linear_q, self.linear_v)

    def forward(self, x, y, attention_mask):
        """
        cross-attention: x,y是两个模型的隐藏层，将x作为q的输入，y作为k和v的输入
        """
        batch_size = x.size(0)
        # (B, S, D) -proj-> (B, S, D) -split-> (B, S, H, W) -trans-> (B, H, S, W)

        # q_s: [batch_size, num_heads, seq_length, h_size]
        q_s = self.linear_q(x).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)

        # k_s: [batch_size, num_heads, seq_length, h_size]
        k_s = self.linear_k(y).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)

        # v_s: [batch_size, num_heads, seq_length, h_size]
        v_s = self.linear_v(x).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)
        # attention_mask = attention_mask.eq(0)

        attention = CalculateAttention()(q_s, k_s, v_s, attention_mask)
        # attention : [batch_size , seq_length , num_heads * h_size]
        attention = attention.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.h_size)

        # output : [batch_size , seq_length , hidden_size]
        output = self.linear_output(attention)

        return output
class PhraseAttention(nn.Module):
  def __init__(self, input_dim):
    super(PhraseAttention, self).__init__()
    # initialize pivot
    self.fc = nn.Linear(input_dim, 1)
    self.cross_attn = nn.MultiheadAttention(input_dim, 8, dropout=0.1)
    self.norm = nn.LayerNorm(input_dim)
    self.dropout = nn.Dropout(0.1)
    self.linear1 = nn.Linear(input_dim, input_dim)
    self.activation = F.relu
    self.dropout3 = nn.Dropout(0.1)
    self.linear2 = nn.Linear(input_dim, input_dim)
    self.dropout4 = nn.Dropout(0.1)
    self.norm3 = nn.LayerNorm(input_dim)
    self.query_pos = nn.Embedding(110, input_dim)

    self.fc1 = nn.Linear(input_dim, 1)
    self.cross_attn1 = nn.MultiheadAttention(input_dim, 8, dropout=0.1)
    self.norm1 = nn.LayerNorm(input_dim)
    self.dropout1 = nn.Dropout(0.1)
    self.linear11 = nn.Linear(input_dim, input_dim)
    self.activation1 = F.relu
    self.dropout31 = nn.Dropout(0.1)
    self.linear21 = nn.Linear(input_dim, input_dim)
    self.dropout41 = nn.Dropout(0.1)
    self.norm31 = nn.LayerNorm(input_dim)
    self.query_pos1 = nn.Embedding(110, input_dim)

    self.attention_cross_2d=Multi_CrossAttention(input_dim,input_dim,8)
    self.attention_cross_3d=Multi_CrossAttention(input_dim,input_dim,8)
    self.dropout2d = nn.Dropout(0.1)
    self.norm2d = nn.LayerNorm(input_dim)
    self.dropout3d = nn.Dropout(0.1)
    self.norm3d = nn.LayerNorm(input_dim)
  def forward_ffn1(self, tgt):

    tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
    tgt = tgt + self.dropout4(tgt2)
    tgt = self.norm3(tgt)
    return tgt
  def forward_ffn2(self, tgt):

    tgt2 = self.linear21(self.dropout31(self.activation1(self.linear11(tgt))))
    tgt = tgt + self.dropout41(tgt2)
    tgt = self.norm31(tgt)
    return tgt

  @staticmethod
  def with_pos_embed(tensor, pos):
      return tensor if pos is None else tensor + pos
  def forward(self, context, input_labels):
    """
    Inputs:
    - context : Variable float (batch, seq_len, input_dim)
    - embedded: Variable float (batch, seq_len, word_vec_size)
    - input_labels: Variable long (batch, seq_len)
    Outputs:
    - attn    : Variable float (batch, seq_len)
    - weighted_emb: Variable float (batch, word_vec_size)
    """
    # print(111111,input_labels)
    bs, _, c =context.shape
    query_pos = self.query_pos.weight
    query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
    tgt = torch.zeros_like(context)
    tgt2 = self.cross_attn(query=self.with_pos_embed(tgt,query_pos).transpose(0, 1),
                    key=context.transpose(0, 1),
                    value=context.transpose(0, 1), key_padding_mask=input_labels)[0].transpose(0, 1)
    tgt2=tgt+self.dropout(tgt2)
    tgt = self.norm(tgt2)
    tgt_2d1 = self.forward_ffn1(tgt)

    query_pos1 = self.query_pos1.weight
    query_pos1 = query_pos1.unsqueeze(0).expand(bs, -1, -1)
    tgt1 = torch.zeros_like(context)
    tgt21 = self.cross_attn1(query=self.with_pos_embed(tgt1, query_pos1).transpose(0, 1),
                           key=context.transpose(0, 1),
                           value=context.transpose(0, 1), key_padding_mask=input_labels)[0].transpose(0, 1)
    tgt21= tgt1 + self.dropout1(tgt21)
    tgt1 = self.norm1(tgt21)
    tgt_3d1 = self.forward_ffn2(tgt1)

    tgt_2d_cross=self.attention_cross_2d(tgt_2d1, tgt_3d1,input_labels)
    tgt_2d=tgt_2d1+self.dropout2d(tgt_2d_cross)
    tgt_2d=self.norm2d(tgt_2d)

    tgt_3d_cross = self.attention_cross_3d(tgt_3d1, tgt_2d1,input_labels)
    tgt_3d = tgt_3d1 + self.dropout3d(tgt_3d_cross)
    tgt_3d = self.norm3d(tgt_3d)

    return tgt_2d,tgt_3d

# class PhraseAttention(nn.Module):
#   def __init__(self, input_dim):
#     super(PhraseAttention, self).__init__()
#     # initialize pivot
#     self.fc = nn.Linear(input_dim, 1)
#     # self.query_embed = nn.Embedding(num_queries, hidden_dim)
#   def forward(self, context, embedded, input_labels):
#     """
#     Inputs:
#     - context : Variable float (batch, seq_len, input_dim)
#     - embedded: Variable float (batch, seq_len, word_vec_size)
#     - input_labels: Variable long (batch, seq_len)
#     Outputs:
#     - attn    : Variable float (batch, seq_len)
#     - weighted_emb: Variable float (batch, word_vec_size)
#     """
#     cxt_scores = self.fc(context).squeeze(2) # (batch, seq_len)
#     attn = F.softmax(cxt_scores)  # (batch, seq_len), attn.sum(1) = 1.
#
#     # mask zeros
#     is_not_zero = (input_labels!=0).float() # (batch, seq_len)
#     attn = attn * is_not_zero # (batch, seq_len)
#     attn = attn / attn.sum(1).view(attn.size(0), 1).expand(attn.size(0), attn.size(1)) # (batch, seq_len)
#
#     # compute weighted embedding
#     # attn3 = attn.unsqueeze(-1)     # (batch, seq_len,1)
#     # weighted_emb = attn3*embedded# (batch, seq_len, word_vec_size)
#     ##############################################################
#     attn3 = attn  # (batch, seq_len,1)
#     weighted_emb = attn3 * embedded  # (batch, seq_len, word_vec_size)
#     # weighted_emb = weighted_emb.squeeze(1)    # (batch, word_vec_size)
#
#     return weighted_emb
class BERT(nn.Module):
    def __init__(self, name: str, train_bert: bool, hidden_dim: int, max_len: int, enc_num):
        super().__init__()
        if name == 'bert-base-uncased':
            self.num_channels = 768
        else:
            self.num_channels = 1024
        self.enc_num = enc_num

        self.bert = BertModel.from_pretrained(name)

        if not train_bert:
            for parameter in self.bert.parameters():
                parameter.requires_grad_(False)

    def forward(self, tensor_list: NestedTensor,attention_mask=None):

        if self.enc_num > 0:
            all_encoder_layers, _ = self.bert(tensor_list,attention_mask=attention_mask)
            # use the output of the X-th transformer encoder layers
            xs = all_encoder_layers[self.enc_num - 1]
        else:
            xs = self.bert.embeddings.word_embeddings(tensor_list.tensors)

        mask = tensor_list.mask.to(torch.bool)
        mask = ~mask
        out = NestedTensor(xs, mask)

        return out
class InputFeatures(object):
    """A single set of features of data."""
    def __init__(self,  tokens, input_ids, input_mask, input_type_ids):
        self.tokens = tokens
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.input_type_ids = input_type_ids
def convert_examples_to_features(examples, seq_length, tokenizer):
    """Loads a data file into a list of `InputBatch`s."""
    features = []
    for (ex_index, example) in enumerate(examples):
        tokens_a = tokenizer.tokenize(example)

        tokens_b = None
        if None:
            tokens_b = tokenizer.tokenize(example.text_b)

        if tokens_b:
            # Modifies `tokens_a` and `tokens_b` in place so that the total
            # length is less than the specified length.
            # Account for [CLS], [SEP], [SEP] with "- 3"
            _truncate_seq_pair(tokens_a, tokens_b, seq_length - 3)
        else:
            # Account for [CLS] and [SEP] with "- 2"
            if len(tokens_a) > seq_length - 2:
                tokens_a = tokens_a[0:(seq_length - 2)]
        tokens = []
        input_type_ids = []
        tokens.append("[CLS]")
        input_type_ids.append(0)
        for token in tokens_a:
            tokens.append(token)
            input_type_ids.append(0)
        tokens.append("[SEP]")
        input_type_ids.append(0)

        if tokens_b:
            for token in tokens_b:
                tokens.append(token)
                input_type_ids.append(1)
            tokens.append("[SEP]")
            input_type_ids.append(1)

        input_ids = tokenizer.convert_tokens_to_ids(tokens)

        # The mask has 1 for real tokens and 0 for padding tokens. Only real
        # tokens are attended to.
        input_mask = [1] * len(input_ids)

        # Zero-pad up to the sequence length.
        while len(input_ids) < seq_length:
            input_ids.append(0)
            input_mask.append(0)
            input_type_ids.append(0)

        assert len(input_ids) == seq_length
        assert len(input_mask) == seq_length
        assert len(input_type_ids) == seq_length
        features.append(
            InputFeatures(
                tokens=tokens,
                input_ids=input_ids,
                input_mask=input_mask,
                input_type_ids=input_type_ids))
    return features
def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

def text_rep(text_org):
    for i in range(len(text_org)):
        pattern = r'(\d+\.?\d*)(?:\s*(-|to|and)\s*(\d+\.?\d*))?\s*meters'
        # 计算新的厘米值并生成替换字符串
        matches = list(re.finditer(pattern, text_org[i]))  # 先找到所有匹配项
        text=text_org[i]
        for match in matches:
            random_text = np.random.random()
            # 提取最小值
            if random_text < 0.5:
                min_meters = float(match.group(1))
                min_centimeters = min_meters * 100
                if match.group(2) is not None and match.group(3) is not None:
                    separator = match.group(2)  # 提取分隔符（- 或 to）
                    max_meters = float(match.group(3))
                    max_centimeters = max_meters * 100
                    # 如果是范围，替换为范围形式，保留原始分隔符
                    if separator == "to":
                        new_text = f"{min_centimeters:.0f} to {max_centimeters:.0f} centimeters"
                    else:
                        new_text = f"{min_centimeters:.0f}-{max_centimeters:.0f} centimeters"
                else:
                    # 如果不是范围，直接替换为单个值
                    new_text = f"{min_centimeters:.0f} centimeters"
                text = text.replace(match.group(0), new_text, 1)
            else:
                min_meters = float(match.group(1))
                min_centimeters = min_meters * 10
                if match.group(2) is not None and match.group(3) is not None:
                    separator = match.group(2)  # 提取分隔符（- 或 to）
                    max_meters = float(match.group(3))
                    max_centimeters = max_meters * 10
                    # 如果是范围，替换为范围形式，保留原始分隔符
                    if separator == "to":
                        new_text = f"{min_centimeters:.1f} to {max_centimeters:.1f} decimeters"
                    else:
                        new_text = f"{min_centimeters:.1f}-{max_centimeters:.1f} decimeters"
                else:
                    # 如果不是范围，直接替换为单个值
                    new_text = f"{min_centimeters:.1f} decimeters"
                text = text.replace(match.group(0), new_text, 1)
        text_org[i] = text
    return text_org
class Mono3DVG(nn.Module):
    """ This is the Mono3DVG-TR network that performs Monocular 3D Visual Grounding """

    def __init__(self, backbone, mono3dvg_transformer, depth_predictor, num_classes,
                 num_queries, num_feature_levels,
                 aux_loss=True, with_box_refine=False, init_box=False,
                 text_encoder_type="roberta-base",
                 freeze_text_encoder=False,
                 ):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            mono3dvg_transformer: depth-aware transformer architecture. See depth_aware_transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For KITTI, we recommend 50 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
            with_box_refine: iterative bounding box refinement
        """
        super().__init__()

        self.num_queries = num_queries
        self.mono3dvg_transformer = mono3dvg_transformer
        self.depth_predictor = depth_predictor
        hidden_dim = mono3dvg_transformer.d_model
        self.num_feature_levels = num_feature_levels

        # grounding heads
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value

        self.bbox_embed = MLP(hidden_dim, hidden_dim, 6, 3)
        self.dim_embed_3d = MLP(hidden_dim, hidden_dim, 3, 2)
        self.angle_embed = MLP(hidden_dim, hidden_dim, 24, 2)
        self.depth_embed = MLP(hidden_dim, hidden_dim, 2, 2)  # depth and deviation

        if init_box == True:
            nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
            nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)

        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.strides)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(backbone.num_channels[0], hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )])

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.with_box_refine = with_box_refine

        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        # if two-stage, the last class_embed and bbox_embed is for region proposal generation
        num_pred = mono3dvg_transformer.decoder.num_layers
        if with_box_refine:
            self.class_embed = _get_clones(self.class_embed, num_pred)
            self.bbox_embed = _get_clones(self.bbox_embed, num_pred)
            nn.init.constant_(self.bbox_embed[0].layers[-1].bias.data[2:], -2.0)
            # hack implementation for iterative bounding box refinement
            self.mono3dvg_transformer.decoder.bbox_embed = self.bbox_embed
            self.dim_embed_3d = _get_clones(self.dim_embed_3d, num_pred)
            self.mono3dvg_transformer.decoder.dim_embed = self.dim_embed_3d
            self.angle_embed = _get_clones(self.angle_embed, num_pred)
            self.depth_embed = _get_clones(self.depth_embed, num_pred)
        else:
            nn.init.constant_(self.bbox_embed.layers[-1].bias.data[2:], -2.0)
            self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
            self.bbox_embed = nn.ModuleList([self.bbox_embed for _ in range(num_pred)])
            self.dim_embed_3d = nn.ModuleList([self.dim_embed_3d for _ in range(num_pred)])
            self.angle_embed = nn.ModuleList([self.angle_embed for _ in range(num_pred)])
            self.depth_embed = nn.ModuleList([self.depth_embed for _ in range(num_pred)])
            self.mono3dvg_transformer.decoder.bbox_embed = None

        self.tokenizer = RobertaTokenizerFast.from_pretrained(text_encoder_type)
        self.text_encoder = RobertaModel.from_pretrained(text_encoder_type)

        if freeze_text_encoder:
            for p in self.text_encoder.parameters():
                p.requires_grad_(False)

        self.expander_dropout = 0.1
        config = self.text_encoder.config
        self.resizer = FeatureResizer(
            input_feat_size=config.hidden_size, ##768
            output_feat_size=hidden_dim,
            dropout=self.expander_dropout,
        )
        # self.fc_depth = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        # self.fc_depth = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
#######################################################################
        # self.fc_depth = nn.Linear(hidden_dim, hidden_dim, bias=True)
        # self.fc = nn.Linear(hidden_dim, hidden_dim, bias=True)
#############################################################################################################
        # self.phrase_2d = PhraseAttention(256)
        # self.phrase_3d = PhraseAttention(256)
        self.phrase_2d_3d = PhraseAttention(256)

#######################################################
        # self.phrase_2d=PhraseAttention(256)
        # # self.resizer_2d = FeatureResizer(
        # #     input_feat_size=config.hidden_size,  ##768
        # #     output_feat_size=hidden_dim,  #256
        # #     dropout=self.expander_dropout,
        # # )
        # self.phrase_3d = PhraseAttention(256)
        # # self.resizer_3d = FeatureResizer(
        # #     input_feat_size=config.hidden_size,  ##768
        # #     output_feat_size=hidden_dim, #256
        # #     dropout=self.expander_dropout,
        # # )
    def forward(self, images, calibs,  img_sizes, text, im_name, instanceID, ann_id):##############################
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels
        """
        features, pos = self.backbone(images)

        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None

        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = torch.zeros(src.shape[0], src.shape[2], src.shape[3]).to(torch.bool).to(src.device)
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)

        device = srcs[0].device
        #############################################################################################
        # text_org=["A blue and black bus, standing approximately 2.9 meters tall, is located about 70 meters north of me, on the road ahead. The only bus in sight, it is facing away from me, moving straight ahead."]
        # text_aug=["A blue and black bus, standing approximately 290 centimeters tall, is located about 7000 centimeters north of me, on the road ahead. The only bus in sight, it is facing away from me, moving straight ahead."]
        # text_aug=["A blue and black bus, standing approximately 290 centimeters tall, is located about 7000 centimeters north of me, on the road ahead. The only bus in sight, it is facing away from me, moving straight ahead."]

        # tokenized = self.tokenizer.batch_encode_plus(text, max_length=110, padding="max_length", truncation=True,return_tensors="pt").to(device)
        # encoded_text = self.text_encoder(**tokenized)
        # text_memory = encoded_text.last_hidden_state.transpose(0, 1)
        # text_mask_org = (~tokenized.attention_mask.ne(1).bool()).int().unsqueeze(2)
        # text_memory_org = self.resizer(text_memory).permute(1,0,2)
        # text_aug=text_rep(text)
        # tokenized = self.tokenizer.batch_encode_plus(text_aug, max_length=110, padding="max_length", truncation=True,return_tensors="pt").to(device)
        # encoded_text = self.text_encoder(**tokenized)
        # text_memory = encoded_text.last_hidden_state.transpose(0, 1)
        # text_mask_aug = (~tokenized.attention_mask.ne(1).bool()).int().unsqueeze(2)
        # text_memory_aug = self.resizer(text_memory).permute(1,0,2)
        # b_cos, _, _ = text_memory_aug.shape
        # # text_mid_org = (text_memory_org * text_mask_org).view(b_cos, -1)
        # # text_mid_aug = (text_memory_aug * text_mask_aug).view(b_cos, -1)
        # # if torch.sum(text_mask_org)>=torch.sum(text_mask_aug):
        # #     mask_final=text_mask_aug
        # # else:
        # #     mask_final=text_mask_org
        # # text_mid_org = (text_memory_org * mask_final).view(b_cos, -1)
        # # text_mid_aug = (text_memory_aug * mask_final).view(b_cos, -1)
        # text_mid_org = (text_memory_org * text_mask_org*text_mask_aug).reshape(b_cos, -1)
        # text_mid_aug = (text_memory_aug * text_mask_aug* text_mask_org).reshape(b_cos, -1)
        # mse = torch.mean((text_mid_org - text_mid_aug) ** 2,dim=-1)
        # euclidean_distance = torch.mean(torch.sqrt(mse))
        # cosine_similarity = torch.mean(F.cosine_similarity(text_mid_org, text_mid_aug, dim=-1))

        ####################################################################
        # text_org = ["A blue and black bus, standing approximately 2.9 meters tall, is located about 70 meters north of me, on the road ahead. The only bus in sight, it is facing away from me, moving straight ahead."]
        # # text_aug = ["A blue and black bus, standing approximately 290 centimeters tall, is located about 7000 centimeters north of me, on the road ahead. The only bus in sight, it is facing away from me, moving straight ahead."]
        # text_aug = ["A blue and black bus, is located north of me, on the road ahead. The only bus in sight, it is facing away from me, moving straight ahead."]
        #
        # tokenized = self.tokenizer.batch_encode_plus(text, max_length=110, padding="max_length", truncation=True,
        #                                              return_tensors="pt").to(device)
        # encoded_text = self.text_encoder(**tokenized)
        # text_memory = encoded_text.last_hidden_state.transpose(0, 1)
        # text_mask_org = (~tokenized.attention_mask.ne(1).bool()).int().unsqueeze(2)
        # text_memory_org = self.fc_depth(self.resizer(text_memory).relu()).permute(1, 0, 2)
        # # text_memory_org = self.resizer(text_memory).permute(1, 0, 2)
        # text_aug = text_rep(text)
        # tokenized = self.tokenizer.batch_encode_plus(text_aug, max_length=110, padding="max_length", truncation=True,
        #                                              return_tensors="pt").to(device)
        # encoded_text = self.text_encoder(**tokenized)
        # text_memory = encoded_text.last_hidden_state.transpose(0, 1)
        # text_mask_aug = (~tokenized.attention_mask.ne(1).bool()).int().unsqueeze(2)
        # text_memory_aug = self.fc_depth(self.resizer(text_memory).relu()).permute(1, 0, 2)
        # # text_memory_aug = self.resizer(text_memory).permute(1, 0, 2)
        # b_cos,_,_=text_memory_aug.shape
        # # if torch.sum(text_mask_org)>=torch.sum(text_mask_aug):
        # #     mask_final=text_mask_aug
        # # else:
        # #     mask_final=text_mask_org
        # # text_mid_org = (text_memory_org * mask_final).view(b_cos, -1)
        # # text_mid_aug = (text_memory_aug * mask_final).view(b_cos, -1)
        # text_mid_org = (text_memory_org * text_mask_org*text_mask_aug).reshape(b_cos, -1)
        # text_mid_aug = (text_memory_aug * text_mask_aug*text_mask_org).reshape(b_cos, -1)
        # mse = torch.mean((text_mid_org - text_mid_aug) ** 2, dim=-1)
        # euclidean_distance = torch.mean(torch.sqrt(mse))
        # cosine_similarity = torch.mean(F.cosine_similarity(text_mid_org, text_mid_aug, dim=-1))

        ####################################################################

        if isinstance(text[0], str):
            # Encode the text
            tokenized = self.tokenizer.batch_encode_plus(text,max_length=110, padding="max_length",truncation=True, return_tensors="pt").to(device)
            encoded_text = self.text_encoder(**tokenized)
            # print(11111111111,tokenized)
            # print(2222222,tokenized.attention_mask)
            text_memory = encoded_text.last_hidden_state.transpose(0, 1)
            text_attention_mask = tokenized.attention_mask.ne(1).bool()
            text_attention_orig=tokenized.attention_mask
            token_orig=tokenized.input_ids
            # print('encoded_text:',encoded_text)
            # print('encoded_text:',encoded_text)
            # Transpose memory because pytorch's attention expects sequence first
            # print('text_memory:',text_memory.shape)
            #text_memory.shape:torch.Size([110, 4, 768])
            # print('text_memory:',text_memory)
            # Invert attention mask that we get from huggingface because its the opposite in pytorch transformer
            ###############################################
            # features = convert_examples_to_features(examples=text, seq_length=110, tokenizer=self.bert_tokenizer)
            # input_ids = torch.tensor(np.array(features[0].input_ids))
            # attention_mask = torch.tensor(np.array(features[0].input_mask))
            # all_encoder_layers, _ = self.bert(input_ids, attention_mask=attention_mask)
            # text_memory = all_encoder_layers[11]
            #######################################################
            # print('text_attention_mask:',text_attention_mask.shape)
            #text_attention_mask: torch.Size([4, 110])
            # print('text_attention_mask:',text_attention_mask)
            # Resize the encoder hidden states to be of the same d_model as the decoder
            text_memory_resized = self.resizer(text_memory)

            # # scaler = StandardScaler()
            # pca = PCA(n_components=2)
            # text_memory_resized1=text_memory_resized.permute(1,0,2).cpu().numpy()
            # text_attention_mask1=text_attention_mask.cpu().numpy()
            # for texti,text_single in enumerate(text_memory_resized1):
            #     x_mask=~text_attention_mask1[texti]
            #     text_single=text_single[x_mask,:]
            #     # X_scaled = scaler.fit_transform(text_single)
            #     # X_pca = pca.fit_transform(X_scaled)
            #     text_single=text_single.mean(axis=1)*1000
            #     print(1111111111,text_single.shape)
            #     reduced_data = pca.fit_transform(text_single)  # 形状 (k, 2)
            #     print(222222222,reduced_data.shape)
            #
            #     # X_pca = reduced_data.mean(axis=0)
            #     self.all_data.append(reduced_data)
            # print(111111111111111,len(self.all_data))
                # print(1111111111111111,X_pca.shape)
            # print('text_memory_resized',text_memory_resized.shape)
            #text_memory_resized torch.Size([110, 4, 256])
            # print('text_memory_resized',text_memory_resized)#########################################################################
            # tokenized_d = self.tokenizer.batch_encode_plus(caption_d, max_length=110, padding="max_length", truncation=True,return_tensors="pt").to(device)
            # encoded_text_d = self.text_encoder(**tokenized_d)
            # text_memory_d = encoded_text_d.last_hidden_state.transpose(0, 1)
            # text_attention_mask_d = tokenized_d.attention_mask.ne(1).bool()
            # text_memory_resized_d = self.resizer_d(text_memory_d)
        else:
            # The text is already encoded, use as is.
            text_attention_mask, text_memory_resized, tokenized = text
        #     ###########################################################
        # text_other=None
        # text_depth=[self.textcross(text_memory_resized,text_memory_resized_d,text_attention_mask_d).permute(1,0,2),text_attention_mask]
        # if lss_learn:
        #     text_other_lss = torch.mean(self.fc(self.leaky_other(text_memory_resized*(1-text_attention_mask.permute(1, 0).unsqueeze(2).to(torch.int)))).permute(1, 0, 2),dim=-1)
        #     text_depth_lss = torch.mean(self.fc_depth(self.leaky_depth(text_memory_resized*(1-text_attention_mask.permute(1, 0).unsqueeze(2).to(torch.int)))).permute(1, 0, 2),dim=-1)
        #     text_other=gumbel_softmax_topk(text_other_lss, tau=1, hard=True, soft_=True).unsqueeze(2)*(text_memory_resized.permute(1, 0, 2))
        #     text_depth=gumbel_softmax_topk(text_depth_lss, tau=1, hard=True, soft_=True).unsqueeze(2)*(text_memory_resized.permute(1, 0, 2))
        #     text_depth = [text_depth,text_attention_mask]
        # else:
        #     text_other = text_memory_resized.permute(1, 0, 2)
        #     text_depth= [text_memory_resized.permute(1, 0, 2),text_attention_mask]
##############################################################################################################################
        # text_depth = [self.fc_depth(text_memory_resized.relu()).permute(1, 0, 2),text_attention_mask]
        # # text_depth=None
######################################################################################################################################
        # # text_memory_hie=text_memory.permute(1,0,2)
        # # text_attention_mask1=text_attention_mask.int()
        # text_memory_resized_2d=self.phrase_2d(text_memory_resized.permute(1, 0, 2),text_attention_mask)
        # # text_memory_resized_2d=self.resizer_2d(text_memory_2d)
        #
        # text_memory_resized_3d = self.phrase_3d(text_memory_resized.permute(1, 0, 2),text_attention_mask)
        # # text_memory_resized_3d = self.resizer_3d(text_memory_3d)

        text_memory_resized_2d,text_memory_resized_3d = self.phrase_2d_3d(text_memory_resized.permute(1, 0, 2), text_attention_mask)
        text_depth=[text_memory_resized_3d,text_attention_mask]
        text_2d=text_memory_resized_2d

        # text_2d=None
        # text_depth=None
        #text_2d shape:(batch,110,256)
        # print(11111111,text_2d.shape)
###############################################################
        # text_memory_hie = text_memory.permute(1, 0, 2)
        # text_attention_mask1 = text_attention_mask.int()
        # text_memory_2d = self.phrase_2d(text_memory_hie, token_orig, text_attention_mask1)
        # tokenized['input_ids']=text_memory_2d.long()
        # encoded_text = self.text_encoder(**tokenized)
        # text_memory_2d = encoded_text.last_hidden_state.transpose(0, 1)
        # text_memory_resized_2d = self.resizer_2d(text_memory_2d).permute(1, 0, 2)
        # # print(11111111111111111,tokenized)
        #
        # text_memory_3d = self.phrase_3d(text_memory_hie, token_orig, text_attention_mask1)
        # tokenized['input_ids']=text_memory_3d.long()
        # encoded_text = self.text_encoder(**tokenized)
        # text_memory_3d = encoded_text.last_hidden_state.transpose(0, 1)
        # text_memory_resized_3d = self.resizer_3d(text_memory_3d).permute(1, 0, 2)
        # text_depth = [text_memory_resized_3d, text_attention_mask]
        # text_2d = text_memory_resized_2d
        # print(222222222222222222,tokenized)

###############################################################
        # print(11111111111111,text_other)
        # permute LenxBxDim to BxLenxDim
        text_memory_resized = text_memory_resized.permute(1, 0, 2)
        # print('srcs:',len(srcs))
        # print('srcs[0]:',len(srcs[0]))
        # print('srcs[0][0]:',len(srcs[0][0]))
        # print('srcs[0][0][0]:',len(srcs[0][0][0]))
        # print('srcs[0][0][0][0]:',len(srcs[0][0][0][0]))


        pred_depth_map_logits, depth_pos_embed, weighted_depth = self.depth_predictor(srcs, masks[1],
                                            pos[1],text_memory_resized, text_attention_mask, im_name, instanceID, ann_id,text_depth=text_depth)################################

        query_embeds = self.query_embed.weight
############################################################################
        # hs, init_reference, inter_references, inter_references_dim, enc_outputs_class, enc_outputs_coord_unact = self.mono3dvg_transformer(
        #     srcs, masks, pos, query_embeds, depth_pos_embed, text_memory_resized, text_attention_mask, im_name,instanceID, ann_id)
        # hs, init_reference, inter_references, inter_references_dim, enc_outputs_class, enc_outputs_coord_unact = self.mono3dvg_transformer(
        #     srcs, masks, pos, query_embeds, depth_pos_embed,text_memory_resized, text_attention_mask, im_name, instanceID, ann_id,text_other=text_2d)
        hs, init_reference, inter_references, inter_references_dim, enc_outputs_class, enc_outputs_coord_unact = self.mono3dvg_transformer(
            srcs, masks, pos, query_embeds, depth_pos_embed,text_memory_resized, text_attention_mask, im_name, instanceID, ann_id,text_other=text_2d,text_3d=text_depth)############################################

        # Average Pooling
        hs = hs.mean(dim=2).unsqueeze(2)
        init_reference = init_reference.mean(dim=1).unsqueeze(1)
        inter_references = inter_references.mean(dim=2).unsqueeze(2)
        inter_references_dim = inter_references_dim.mean(dim=2).unsqueeze(2)

        outputs_coords = []
        outputs_classes = []
        outputs_3d_dims = []
        outputs_depths = []
        outputs_angles = []

        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)

            tmp = self.bbox_embed[lvl](hs[lvl])
            if reference.shape[-1] == 6:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference

            # 3d center + 2d box
            outputs_coord = tmp.sigmoid()
            outputs_coords.append(outputs_coord)

            # classes
            outputs_class = self.class_embed[lvl](hs[lvl])
            outputs_classes.append(outputs_class)

            # 3D sizes
            size3d = inter_references_dim[lvl]
            outputs_3d_dims.append(size3d)

            # depth_geo
            box2d_height_norm = outputs_coord[:, :, 4] + outputs_coord[:, :, 5]
            box2d_height = torch.clamp(box2d_height_norm * img_sizes[:, 1: 2], min=1.0)
            depth_geo = size3d[:, :, 0] / box2d_height * calibs[:, 0, 0].unsqueeze(1)

            # depth_reg
            depth_reg = self.depth_embed[lvl](hs[lvl])

            # depth_map
            outputs_center3d = ((outputs_coord[..., :2] - 0.5) * 2).unsqueeze(2).detach()
            depth_map = F.grid_sample(
                weighted_depth.unsqueeze(1),
                outputs_center3d,
                mode='bilinear',
                align_corners=True).squeeze(1)


            # depth average + sigma
            depth_ave = torch.cat([((1. / (depth_reg[:, :, 0: 1].sigmoid() + 1e-6) - 1.) + depth_geo.unsqueeze(-1) + depth_map) / 3,
                                    depth_reg[:, :, 1: 2]], -1)
            outputs_depths.append(depth_ave)

            # angles
            outputs_angle = self.angle_embed[lvl](hs[lvl])
            outputs_angles.append(outputs_angle)

        outputs_coord = torch.stack(outputs_coords)
        outputs_class = torch.stack(outputs_classes)
        outputs_3d_dim = torch.stack(outputs_3d_dims)
        outputs_depth = torch.stack(outputs_depths)
        outputs_angle = torch.stack(outputs_angles)

        out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
        out['pred_3d_dim'] = outputs_3d_dim[-1]
        out['pred_depth'] = outputs_depth[-1]
        out['pred_angle'] = outputs_angle[-1]
        out['pred_depth_map_logits'] = pred_depth_map_logits


        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(
                outputs_class, outputs_coord, outputs_3d_dim, outputs_angle, outputs_depth)
        # print(self.all_data)
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord, outputs_3d_dim, outputs_angle, outputs_depth):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_boxes': b,
                 'pred_3d_dim': c, 'pred_angle': d, 'pred_depth': e}
                for a, b, c, d, e in zip(outputs_class[:-1], outputs_coord[:-1],
                                         outputs_3d_dim[:-1], outputs_angle[:-1], outputs_depth[:-1])]


class SetCriterion(nn.Module):
    """ This class computes the loss for Mono3DVG-TR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, num_classes, matcher, weight_dict, focal_alpha, losses):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.ddn_loss = DDNLoss()  # for depth map

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (Binary focal loss)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)

        target_classes[idx] = target_classes_o.squeeze().long()

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]+1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

        target_classes_onehot = target_classes_onehot[:, :, :-1]
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_3dcenter(self, outputs, targets, indices, num_boxes):

        idx = self._get_src_permutation_idx(indices)
        src_3dcenter = outputs['pred_boxes'][:, :, 0: 2][idx]
        target_3dcenter = torch.cat([t['boxes_3d'][:, 0: 2][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_3dcenter = F.l1_loss(src_3dcenter, target_3dcenter, reduction='none')
        losses = {}
        losses['loss_center'] = loss_3dcenter.sum() / num_boxes
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):

        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_2dboxes = outputs['pred_boxes'][:, :, 2: 6][idx]
        target_2dboxes = torch.cat([t['boxes_3d'][:, 2: 6][i] for t, (_, i) in zip(targets, indices)], dim=0)

        # l1
        loss_bbox = F.l1_loss(src_2dboxes, target_2dboxes, reduction='none')
        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        # giou
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes_3d'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcylrtb_to_xyxy(src_boxes),
            box_ops.box_cxcylrtb_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def loss_depths(self, outputs, targets, indices, num_boxes):

        idx = self._get_src_permutation_idx(indices)
        src_depths = outputs['pred_depth'][idx]
        target_depths = torch.cat([t['depth'][i] for t, (_, i) in zip(targets, indices)], dim=0).squeeze()

        depth_input, depth_log_variance = src_depths[:, 0], src_depths[:, 1]
        depth_loss = 1.4142 * torch.exp(-depth_log_variance) * torch.abs(depth_input - target_depths) + depth_log_variance
        losses = {}
        losses['loss_depth'] = depth_loss.sum() / num_boxes
        return losses

    def loss_dims(self, outputs, targets, indices, num_boxes):

        idx = self._get_src_permutation_idx(indices)
        src_dims = outputs['pred_3d_dim'][idx]
        target_dims = torch.cat([t['size_3d'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        dimension = target_dims.clone().detach()
        dim_loss = torch.abs(src_dims - target_dims)
        dim_loss /= dimension
        with torch.no_grad():
            compensation_weight = F.l1_loss(src_dims, target_dims) / dim_loss.mean()
        dim_loss *= compensation_weight
        losses = {}
        losses['loss_dim'] = dim_loss.sum() / num_boxes
        return losses

    def loss_angles(self, outputs, targets, indices, num_boxes):

        idx = self._get_src_permutation_idx(indices)
        heading_input = outputs['pred_angle'][idx]
        target_heading_cls = torch.cat([t['heading_bin'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        target_heading_res = torch.cat([t['heading_res'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        heading_input = heading_input.view(-1, 24)
        heading_target_cls = target_heading_cls.view(-1).long()
        heading_target_res = target_heading_res.view(-1)

        # classification loss
        heading_input_cls = heading_input[:, 0:12]
        cls_loss = F.cross_entropy(heading_input_cls, heading_target_cls, reduction='none')

        # regression loss
        heading_input_res = heading_input[:, 12:24]
        cls_onehot = torch.zeros(heading_target_cls.shape[0], 12).cuda().scatter_(dim=1, index=heading_target_cls.view(-1, 1), value=1)
        heading_input_res = torch.sum(heading_input_res * cls_onehot, 1)
        reg_loss = F.l1_loss(heading_input_res, heading_target_res, reduction='none')

        angle_loss = cls_loss + reg_loss
        losses = {}
        losses['loss_angle'] = angle_loss.sum() / num_boxes
        return losses

    def loss_depth_map(self, outputs, targets, indices, num_boxes):
        depth_map_logits = outputs['pred_depth_map_logits']

        num_gt_per_img = [len(t['boxes']) for t in targets]
        gt_boxes2d = torch.cat([t['boxes'] for t in targets], dim=0) * torch.tensor([80, 24, 80, 24], device='cuda')
        gt_boxes2d = box_ops.box_cxcywh_to_xyxy(gt_boxes2d)
        gt_center_depth = torch.cat([t['depth'] for t in targets], dim=0).squeeze(dim=1)

        losses = dict()
        losses["loss_depth_map"] = self.ddn_loss(
            depth_map_logits, gt_boxes2d, num_gt_per_img, gt_center_depth)
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'depths': self.loss_depths,
            'dims': self.loss_dims,
            'angles': self.loss_angles,
            'center': self.loss_3dcenter,
            'depth_map': self.loss_depth_map,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == 'depth_map':
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses



class FeatureResizer(nn.Module):
    """
    This class takes as input a set of embeddings of dimension C1 and outputs a set of
    embedding of dimension C2, after a linear transformation, dropout and normalization (LN).
    """

    def __init__(self, input_feat_size, output_feat_size, dropout, do_ln=True):
        super().__init__()
        self.do_ln = do_ln
        # Object feature encoding
        self.fc = nn.Linear(input_feat_size, output_feat_size, bias=True)
        self.layer_norm = nn.LayerNorm(output_feat_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoder_features):
        x = self.fc(encoder_features)
        if self.do_ln:
            x = self.layer_norm(x)
        output = self.dropout(x)
        return output

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build(cfg):
    # backbone
    backbone = build_backbone(cfg)

    # depth prediction and depth encoder module
    depth_predictor = DepthPredictor(cfg)

    # visual encoder and text-guided adapter and grounding encoder
    mono3dvg_trans = build_mono3dvg_trans(cfg)
    # Mono3DVG
    model = Mono3DVG(
        backbone,
        mono3dvg_trans,
        depth_predictor,
        num_classes=cfg['num_classes'],
        num_queries=cfg['num_queries'],
        aux_loss=cfg['aux_loss'],
        num_feature_levels=cfg['num_feature_levels'],
        with_box_refine=cfg['with_box_refine'],
        init_box=cfg['init_box'],
        freeze_text_encoder=cfg['freeze_text_encoder'],
    )

    # matcher
    matcher = build_matcher(cfg)

    # loss
    weight_dict = {'loss_ce': cfg['cls_loss_coef'], 'loss_bbox': cfg['bbox_loss_coef']}
    weight_dict['loss_giou'] = cfg['giou_loss_coef']
    weight_dict['loss_dim'] = cfg['dim_loss_coef']
    weight_dict['loss_angle'] = cfg['angle_loss_coef']
    weight_dict['loss_depth'] = cfg['depth_loss_coef']
    weight_dict['loss_center'] = cfg['3dcenter_loss_coef']
    weight_dict['loss_depth_map'] = cfg['depth_map_loss_coef']

    # TODO this is a hack
    if cfg['aux_loss']:
        aux_weight_dict = {}
        for i in range(cfg['dec_layers'] - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        aux_weight_dict.update({k + f'_enc': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    losses = ['labels', 'boxes', 'cardinality', 'depths', 'dims', 'angles', 'center', 'depth_map']
    
    criterion = SetCriterion(
        cfg['num_classes'],
        matcher=matcher,
        weight_dict=weight_dict,
        focal_alpha=cfg['focal_alpha'],
        losses=losses)
    device = torch.device(cfg['device'])
    criterion.to(device)
    
    return model, criterion
