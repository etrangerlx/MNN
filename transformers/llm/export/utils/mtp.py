import torch
import torch.nn as nn
from typing import Optional, Tuple

from .transformers import Attention, Decoder, RMSNorm
from utils.custom_op import FakeLinear
from utils.spinner import spinner_run
from .torch_utils import onnx_export

class Mtp(torch.nn.Module):
    def __init__(self, mtp, base):
        super().__init__()
        self.model_type = base.config.model_type
        self.mtp = mtp
        self.embed_ = base.embed
        self.lm_ = base.lm
        self.rotary = base.rotary

        self.config = base.config
        if not hasattr(base.config, 'head_dim'):
            self.config.head_dim = base.head_dim
        self.hidden_size = self.config.hidden_size
        self.num_attention_heads = self.config.num_attention_heads
        self.past_kv_shape = [self.config.num_hidden_layers, 2, 1, 0, self.config.num_key_value_heads, self.config.head_dim]
        self.load()
        self.unloaded_ops = {}


    @staticmethod
    def get_mtp(model_type):
        mtps = {
            'mimo': MimoMtp,
            'poi_qwen2_mtp' : PoiQwenMtp,
            'qwen3_5': Qwen3_5Mtp,
            'qwen3_5_moe': Qwen3_5Mtp,
            'qwen3_5_text': Qwen3_5Mtp,
        }
        if model_type in mtps:
            return mtps[model_type]
        return None

    @spinner_run(f'export onnx model to ')
    def export(self, onnx_path):
        onnx_model = f'{onnx_path}/mtp.onnx'

        # unload linear weight to save export memory
        self.unload_param()

        self.seq_len = 3
        input_ids = torch.arange(3, dtype=torch.long)
        attention_mask =  (1 - torch.tril(torch.ones([1, 1, self.seq_len, self.seq_len]))) * torch.finfo(torch.float32).min
        position_ids = torch.arange(self.seq_len, dtype=torch.int).unsqueeze(0)
        hidden_states = torch.ones([self.seq_len, 1, self.hidden_size], dtype=torch.float)

        # For export onnx, don't need image or audio's embedding
        input_embed = self.embed_(input_ids)
        past_key_values = torch.zeros(self.past_kv_shape[1:])
        logits_index = torch.tensor([-1], dtype=torch.int32)
        # export to onnx
        with torch.no_grad():
            onnx_export(
                self, (input_embed, hidden_states, attention_mask, position_ids, past_key_values, logits_index),
                onnx_model,
                input_names=[
                    'input_embed', 'hidden_states',
                    'attention_mask', 'position_ids',
                    'past_key_values', 'logits_index'
                ],
                output_names=['logits', 'presents'],
                dynamic_axes={
                    "input_embed" : { 0: "seq_len" },
                    "hidden_states" : { 0: "seq_len" },
                    "attention_mask" : { 2: "seq_len", 3: "seq_len" },
                    "position_ids" : { 1: "seq_len" },
                    "past_key_values" : { 2: "history_len" }
                })
        return onnx_model

    def load(self):
        raise NotImplementedError

    def forward(self, images):
        raise NotImplementedError


class MimoMtp(Mtp):
    def __init__(self, mtp, base):
        super().__init__(mtp, base)

    def load(self):
        self.mtp.eval()
        self.token_layernorm = getattr(self.mtp[0], 'token_layernorm')
        self.hidden_layernorm = getattr(self.mtp[0], 'hidden_layernorm')
        self.input_proj = getattr(self.mtp[0], 'input_proj')
        self.input_layernorm = getattr(self.mtp[0], 'input_layernorm')
        self.self_attn = getattr(self.mtp[0], 'self_attn')
        self.post_attention_layernorm = getattr(self.mtp[0], 'post_attention_layernorm')
        self.mlp = getattr(self.mtp[0], 'mlp')
        self.final_layernorm = getattr(self.mtp[0], 'final_layernorm')
        self.self_attn = Attention(self.self_attn, 0, self.config, self.rotary, self.config.model_map)

    def unload_param(self):
        def build_faker(real, name):
            faker = FakeLinear(real.in_features, real.out_features, real.bias is not None, name)
            self.unloaded_ops[name] = real
            return faker
        # replace linear with fakelinear to save export memory and time
        with torch.no_grad():
            # different kv cache shape in different layers
            if isinstance(self.num_attention_heads, list):
                self.self_attn.export_fused_attn = True
            for name, child in self.self_attn.named_children():
                if isinstance(child, torch.nn.Linear):
                    setattr(self.self_attn, name, build_faker(child, f'/mtp_layers.0/self_attn/{name}/Linear'))
            for name, child in self.mlp.named_children():
                if isinstance(child, torch.nn.Linear):
                    setattr(self.mlp, name, build_faker(child, f'/mtp_layers.0/mlp/{name}/Linear'))
            self.input_proj = build_faker(self.input_proj, f'/mtp/input_proj/Linear')

    def forward(self,
                input_embeds: torch.Tensor,
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor,
                position_ids: torch.Tensor,
                past_key_values: Optional[Tuple[torch.Tensor]] = None,
                logits_index: int = -1
                ):
        input_embeds = input_embeds.view(1, -1, self.hidden_size)
        hidden_states = hidden_states.view(1, -1, self.hidden_size)
        hidden_states = hidden_states[:, 0 : input_embeds.size(1), :]

        input_embeds = self.token_layernorm(input_embeds)
        previous_hidden_states = self.hidden_layernorm(hidden_states)
        hidden_states = self.input_proj(torch.cat([previous_hidden_states, input_embeds], dim=-1))
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        rotary_pos_emb = self.rotary(position_ids)

        # Self Attention
        hidden_states, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            rotary_pos_emb=rotary_pos_emb,
            attention_mask=attention_mask,
            past_key_value=past_key_values,
        )

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        hidden_states = hidden_states[:, logits_index:, :]
        hidden_states = self.final_layernorm(hidden_states)

        logits = self.lm_(hidden_states)
        return logits, present_key_value

class PoiQwenMtp(Mtp):
    def __init__(self, mtp, base):
        self.num_mtp_layers = 2
        super().__init__(mtp, base)

    def load(self):
        self.mtp[0].eval()
        self.mtp[1].eval()
        self.decode_layers = nn.ModuleList([])
        self.hidden_norm = nn.ModuleList([])
        self.last_norm = nn.ModuleList([])

        with torch.no_grad():
            for i in range(self.num_mtp_layers):
                self.decode_layers.append(getattr(self.mtp[i], 'layers'))
                self.hidden_norm.append(getattr(self.mtp[i], 'RMSorm_MTP_1'))
                self.last_norm.append(getattr(self.mtp[i], 'norm'))

        self.input_layernorm = nn.ModuleList([])
        self.post_attention_layernorm = nn.ModuleList([])
        self.mlp = nn.ModuleList([])
        self.self_attn = nn.ModuleList([])

        with torch.no_grad():
            for i in range(self.num_mtp_layers):
                self.input_layernorm.append(getattr(self.decode_layers[i], 'input_layernorm'))
                self.ori_attn = getattr(self.decode_layers[i], 'self_attn')
                self.post_attention_layernorm.append(getattr(self.decode_layers[i], 'post_attention_layernorm'))
                self.mlp.append(getattr(self.decode_layers[i], 'mlp'))
                self.self_attn.append(Attention(self.ori_attn, i, self.config))

    def unload_param(self):
        def build_faker(real, name):
            faker = FakeLinear(real.in_features, real.out_features, real.bias is not None, name)
            self.unloaded_ops[name] = real
            return faker
        # replace linear with fakelinear to save export memory and time
        with torch.no_grad():
            for i in range(self.num_mtp_layers):
                # different kv cache shape in different layers
                if isinstance(self.num_attention_heads, list):
                    self.self_attn[i].export_fused_attn = True
                for name, child in self.self_attn[i].named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.self_attn[i], name, build_faker(child, f'/mtp_layers.{i}/self_attn/{name}/Linear'))
                for name, child in self.mlp[i].named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.mlp[i], name, build_faker(child, f'/mtp_layers.{i}/mlp/{name}/Linear'))

    def forward(self,
                input_embeds: torch.Tensor,
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor,
                position_ids: torch.Tensor,
                past_key_values: Optional[Tuple[torch.Tensor]] = None,
                logits_index: int = -1
                ):
        present_key_value = []
        # [1, -1, self.hidden_size]
        mtp_hidden_states = []

        rotary_pos_emb = self.rotary(position_ids)
        hidden_states = hidden_states.view(1, -1, self.hidden_size)
        hidden_states = hidden_states[:, 0 : input_embeds.size(0), :]

        for i in range(self.num_mtp_layers):
            # first norm
            hidden_states = self.hidden_norm[i](hidden_states)

            # Decoder Layer
            residual = hidden_states
            hidden_states = self.input_layernorm[i](hidden_states)

            # Self Attention
            hidden_states, kv = self.self_attn[i](
                hidden_states=hidden_states,
                rotary_pos_emb=rotary_pos_emb,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
            )
            present_key_value.append(kv)

            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.post_attention_layernorm[i](hidden_states)
            hidden_states = self.mlp[i](hidden_states)
            hidden_states = residual + hidden_states

            # last norm
            hidden_states = self.last_norm[i](hidden_states)

            mtp_hidden_states.append(hidden_states)
            hidden_states = mtp_hidden_states[i]

        for i in range(self.num_mtp_layers):
            mtp_hidden_states[i] = mtp_hidden_states[i][:, logits_index:, :]

        mtp_logits = self.lm_(mtp_hidden_states[0])
        for i in range(self.num_mtp_layers-1):
            logits = self.lm_(mtp_hidden_states[i+1])
            mtp_logits = torch.cat([mtp_logits, logits], dim=0)
        return mtp_logits, present_key_value


class Qwen3_5Mtp(Mtp):
    """MTP export adapter for Qwen3.5 hybrid-attention models.

    Qwen3.5 checkpoints carry mtp.* weights (one decoder layer plus an
    embedding/hidden projection), but transformers does not instantiate them.
    We rebuild the layer from raw safetensors weights and wrap it with MNN's
    Decoder to share the main model's full-attention export path (q_norm/k_norm
    gamma, RoPE, fused ops).
    """

    def __init__(self, mtp, base):
        # mtp is a dict: {'state': <safetensors mtp.* tensors>}
        super().__init__(mtp, base)

    @spinner_run(f'export onnx model to ')
    def export(self, onnx_path):
        onnx_model = f'{onnx_path}/mtp.onnx'
        self.unload_param()
        self.seq_len = 3
        input_ids = torch.arange(3, dtype=torch.long)
        attention_mask = (1 - torch.tril(torch.ones([1, 1, self.seq_len, self.seq_len]))) * torch.finfo(torch.float32).min
        position_ids = torch.arange(self.seq_len, dtype=torch.int).unsqueeze(0)
        hidden_states = torch.ones([self.seq_len, 1, self.hidden_size], dtype=torch.float)
        input_embed = self.embed_(input_ids)
        logits_index = torch.tensor([-1], dtype=torch.int32)
        with torch.no_grad():
            onnx_export(
                self, (input_embed, hidden_states, attention_mask, position_ids, logits_index),
                onnx_model,
                input_names=['input_embed', 'hidden_states', 'attention_mask', 'position_ids', 'logits_index'],
                output_names=['logits'],
                dynamic_axes={
                    'input_embed': {0: 'seq_len'},
                    'hidden_states': {0: 'seq_len'},
                    'attention_mask': {2: 'seq_len', 3: 'seq_len'},
                    'position_ids': {1: 'seq_len'},
                })
        return onnx_model

    def load(self):
        import copy
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
        )

        state = self.mtp['state']
        origin = self.config.origin_config
        text_config = origin.text_config if hasattr(origin, 'text_config') else origin

        # MTP layer is a standard full-attention decoder layer. Qwen3.5 is a
        # hybrid model where layer_types[0] is linear_attention, so pick the
        # first full_attention index to get a self_attn-based layer skeleton.
        layer_types = getattr(text_config, 'layer_types', None)
        full_idx = 0
        if layer_types:
            for idx, kind in enumerate(layer_types):
                if kind == 'full_attention':
                    full_idx = idx
                    break
        layer = Qwen3_5DecoderLayer(copy.deepcopy(text_config), full_idx)
        layer.eval()
        layer_state = {}
        for key, value in state.items():
            if key.startswith('mtp.layers.0.'):
                layer_state[key[len('mtp.layers.0.'):]] = value
        missing, unexpected = layer.load_state_dict(layer_state, strict=False)
        if missing:
            raise RuntimeError(f'Qwen3.5 MTP layer missing weights: {missing}')
        lm_dtype = self.lm_.lm.weight.dtype
        layer = layer.to(lm_dtype)
        self.decoder = Decoder(layer, 0, self.config, self.rotary, self.config.model_map)

        eps = getattr(text_config, 'rms_norm_eps', 1e-6)
        # Qwen3.5 RMSNorm stores weights as offsets: effective gamma = 1 + w (zero-init in HF).
        def load_norm(offset_key):
            return torch.nn.Parameter((state[offset_key].float() + 1.0).to(lm_dtype).clone())
        self.pre_fc_norm_embedding = RMSNorm(self.hidden_size, eps=float(eps))
        self.pre_fc_norm_hidden = RMSNorm(self.hidden_size, eps=float(eps))
        self.pre_fc_norm_embedding.weight = load_norm('mtp.pre_fc_norm_embedding.weight')
        self.pre_fc_norm_hidden.weight = load_norm('mtp.pre_fc_norm_hidden.weight')
        self.fc = torch.nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False)
        self.fc.weight = torch.nn.Parameter(state['mtp.fc.weight'].to(lm_dtype).clone())
        self.norm = RMSNorm(self.hidden_size, eps=float(eps))
        self.norm.weight = load_norm('mtp.norm.weight')

    def unload_param(self):
        def build_faker(real, name):
            faker = FakeLinear(real.in_features, real.out_features, real.bias is not None, name)
            self.unloaded_ops[name] = real
            return faker

        with torch.no_grad():
            attn = self.decoder.self_attn
            # Emit the LlmExporter::FusedAttention custom op (same as the main model):
            # the standard path traces without past KV and exports a stateless
            # attention whose decode rounds lose all cross-block context.
            attn.export_fused_attn = True
            for name, child in attn.named_children():
                if isinstance(child, torch.nn.Linear):
                    setattr(attn, name, build_faker(child, f'/mtp_layers.0/self_attn/{name}/Linear'))
            mlp = self.decoder.mlp
            for name, child in mlp.named_children():
                if isinstance(child, torch.nn.Linear):
                    setattr(mlp, name, build_faker(child, f'/mtp_layers.0/mlp/{name}/Linear'))
            self.fc = build_faker(self.fc, '/mtp/fc/Linear')

    def forward(self,
                input_embeds: torch.Tensor,
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor,
                position_ids: torch.Tensor,
                logits_index: int = -1):
        # Qwen3.5 weights are bf16; input_embed already carries the model dtype.
        dtype = input_embeds.dtype
        input_embeds = input_embeds.view(1, -1, self.hidden_size)
        hidden_states = hidden_states.view(1, -1, self.hidden_size).to(dtype)
        hidden_states = hidden_states[:, 0:input_embeds.size(1), :]

        emb = self.pre_fc_norm_embedding(input_embeds)
        hid = self.pre_fc_norm_hidden(hidden_states)
        hidden_states = self.fc(torch.cat([emb, hid], dim=-1))

        rotary_pos_emb = self.rotary(position_ids)
        if rotary_pos_emb.dtype != dtype:
            rotary_pos_emb = rotary_pos_emb.to(dtype)
        hidden_states = self.decoder(hidden_states, rotary_pos_emb, attention_mask)
        hidden_states = hidden_states[:, logits_index:, :]
        hidden_states = self.norm(hidden_states)
        logits = self.lm_(hidden_states)
        return logits, None