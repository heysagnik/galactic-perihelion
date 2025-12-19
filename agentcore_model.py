"""
AgentCore-400M Model Implementation

A sub-500M parameter transformer architecture with:
- Hybrid Sparse-Dense Attention
- Block-wise Weight Sharing
- Selective Mixture of Experts
- Grouped Query Attention (GQA)
- SwiGLU Activation
"""

import math
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from agentcore_config import AgentCoreConfig, AGENTCORE_400M


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""
    
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 16384,
        base: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2).float() / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(max_position_embeddings)
    
    def _set_cos_sin_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
    
    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_position_embeddings:
            self._set_cos_sin_cache(seq_len)
        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors."""
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class AgentCoreAttention(nn.Module):
    """
    Multi-Head Attention with Grouped Query Attention (GQA).
    Supports both dense and sparse attention modes.
    """
    
    def __init__(self, config: AgentCoreConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        
        # Determine if this layer uses sparse attention
        self.use_sparse = (
            config.use_sparse_attention 
            and layer_idx in config.sparse_attention_layers
        )
        self.sparse_window = config.sparse_window_size
        self.sparse_global = config.sparse_global_tokens
        
        # Projections
        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias
        )
        
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )
    
    def _repeat_kv(self, hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        """Repeat KV heads to match query heads for GQA."""
        batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        hidden_states = hidden_states[:, :, None, :, :].expand(
            batch, num_kv_heads, n_rep, seq_len, head_dim
        )
        return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)
    
    def _sparse_attention_mask(
        self, 
        seq_len: int, 
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Create sparse attention mask with sliding window + global tokens."""
        # Start with all -inf
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
        
        for i in range(seq_len):
            # Local window
            start = max(0, i - self.sparse_window // 2)
            end = min(seq_len, i + self.sparse_window // 2 + 1)
            mask[i, start:end] = 0.0
            
            # Global tokens (first N tokens are always visible)
            mask[i, :self.sparse_global] = 0.0
            
            # Global tokens can see everything
            if i < self.sparse_global:
                mask[i, :] = 0.0
        
        return mask
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor]]]:
        batch_size, seq_len, _ = hidden_states.size()
        
        # Project Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            batch_size, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            batch_size, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        
        # Apply rotary embeddings
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        
        cos, sin = self.rotary_emb(hidden_states, seq_len)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_ids
        )
        
        # Handle KV cache
        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        
        past_key_value = (key_states, value_states) if use_cache else None
        
        # Repeat KV for GQA
        key_states = self._repeat_kv(key_states, self.num_key_value_groups)
        value_states = self._repeat_kv(value_states, self.num_key_value_groups)
        
        # Compute attention scores
        attn_weights = torch.matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(self.head_dim)
        
        # Apply attention mask
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        # Apply sparse mask if enabled
        if self.use_sparse and seq_len > self.sparse_window:
            sparse_mask = self._sparse_attention_mask(
                key_states.size(2), 
                device=attn_weights.device,
                dtype=attn_weights.dtype,
            )
            attn_weights = attn_weights + sparse_mask.unsqueeze(0).unsqueeze(0)
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )
        attn_weights = F.dropout(attn_weights, p=self.config.attention_dropout, training=self.training)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value_states)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        
        return attn_output, past_key_value


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""
    
    def __init__(self, config: AgentCoreConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoELayer(nn.Module):
    """Mixture of Experts Layer with Top-K routing."""
    
    def __init__(self, config: AgentCoreConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.top_k = config.experts_per_token
        
        # Router
        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        
        # Experts (each is a SwiGLU FFN)
        self.experts = nn.ModuleList([
            SwiGLU(config) for _ in range(self.num_experts)
        ])
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.size()
        
        # Flatten for routing
        hidden_flat = hidden_states.view(-1, hidden_dim)
        
        # Compute router logits
        router_logits = self.router(hidden_flat)
        router_probs = F.softmax(router_logits, dim=-1)
        
        # Top-K routing
        topk_weights, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        
        # Compute expert outputs
        output = torch.zeros_like(hidden_flat)
        
        for expert_idx in range(self.num_experts):
            # Find tokens routed to this expert
            expert_mask = (topk_indices == expert_idx).any(dim=-1)
            if not expert_mask.any():
                continue
            
            # Get tokens for this expert
            expert_input = hidden_flat[expert_mask]
            expert_output = self.experts[expert_idx](expert_input)
            
            # Get weights for this expert
            weight_mask = (topk_indices == expert_idx)
            expert_weights = (topk_weights * weight_mask.float()).sum(dim=-1, keepdim=True)
            
            # Add weighted output
            output[expert_mask] += expert_output * expert_weights[expert_mask]
        
        return output.view(batch_size, seq_len, hidden_dim)


class AgentCoreDecoderLayer(nn.Module):
    """Single transformer decoder layer."""
    
    def __init__(self, config: AgentCoreConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        
        # Attention
        self.self_attn = AgentCoreAttention(config, layer_idx)
        
        # FFN or MoE
        if config.use_moe and layer_idx in config.moe_layers:
            self.mlp = MoELayer(config)
            self.is_moe = True
        else:
            self.mlp = SwiGLU(config)
            self.is_moe = False
        
        # Layer norms
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor]]]:
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, present_key_value = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states
        
        # FFN/MoE with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states, present_key_value


class AgentCoreModel(nn.Module):
    """
    AgentCore-400M Transformer Model.
    
    Features:
    - Hybrid Sparse-Dense Attention
    - Block-wise Weight Sharing
    - Selective Mixture of Experts
    - Grouped Query Attention
    """
    
    def __init__(self, config: AgentCoreConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # Create layers with optional weight sharing
        self.layers = nn.ModuleList()
        
        if config.use_weight_sharing:
            # Create shared layer pairs
            for group_idx in range(config.weight_sharing_groups):
                base_layer_idx = group_idx * 2
                # Create base layer
                base_layer = AgentCoreDecoderLayer(config, base_layer_idx)
                self.layers.append(base_layer)
                # Second layer shares weights with base (same reference)
                self.layers.append(base_layer)
        else:
            # Standard layers without sharing
            for layer_idx in range(config.num_layers):
                self.layers.append(AgentCoreDecoderLayer(config, layer_idx))
        
        # Final normalization
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
    
    def _prepare_causal_mask(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Create causal attention mask."""
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype),
            diagonal=1,
        )
        return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor]]]]:
        batch_size, seq_len = input_ids.size()
        
        # Get embeddings
        hidden_states = self.embed_tokens(input_ids)
        
        # Prepare causal mask
        if attention_mask is None:
            attention_mask = self._prepare_causal_mask(
                batch_size, seq_len, input_ids.device, hidden_states.dtype
            )
        
        # Prepare position IDs
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        
        # Initialize cache
        present_key_values = [] if use_cache else None
        
        # Forward through layers
        for idx, layer in enumerate(self.layers):
            past_kv = past_key_values[idx] if past_key_values is not None else None
            
            hidden_states, present_kv = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_kv,
                use_cache=use_cache,
            )
            
            if use_cache:
                present_key_values.append(present_kv)
        
        # Final normalization
        hidden_states = self.norm(hidden_states)
        
        return hidden_states, present_key_values


class AgentCoreForCausalLM(nn.Module):
    """AgentCore model with causal language modeling head."""
    
    def __init__(self, config: AgentCoreConfig):
        super().__init__()
        self.config = config
        self.model = AgentCoreModel(config)
        
        # LM head (optionally tied with embeddings)
        if config.tie_word_embeddings:
            self.lm_head = None  # Will use embed_tokens.weight
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    
    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens
    
    def get_output_embeddings(self) -> nn.Linear:
        if self.lm_head is None:
            # Create a view that uses embedding weights
            return self.model.embed_tokens
        return self.lm_head
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor]]] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> dict:
        # Forward through transformer
        hidden_states, present_key_values = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        
        # Compute logits
        if self.lm_head is None:
            logits = F.linear(hidden_states, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden_states)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        
        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": present_key_values,
        }
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> torch.Tensor:
        """Simple autoregressive generation."""
        self.eval()
        
        for _ in range(max_new_tokens):
            # Forward pass
            outputs = self.forward(input_ids, use_cache=False)
            logits = outputs["logits"]
            
            # Get next token logits
            next_token_logits = logits[:, -1, :] / temperature
            
            if do_sample:
                # Top-K filtering
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float("-inf")
                
                # Top-P filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        dim=-1, index=sorted_indices, src=sorted_indices_to_remove
                    )
                    next_token_logits[indices_to_remove] = float("-inf")
                
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            # Stop if EOS
            if (next_token == self.config.eos_token_id).all():
                break
        
        return input_ids


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_unique_parameters(model: nn.Module) -> int:
    """Count unique parameters (accounts for weight sharing)."""
    seen = set()
    total = 0
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


if __name__ == "__main__":
    # Test model instantiation
    print("=" * 60)
    print("AgentCore-400M Model Test")
    print("=" * 60)
    
    config = AGENTCORE_400M
    model = AgentCoreForCausalLM(config)
    
    # Count parameters
    total_params = count_parameters(model)
    unique_params = count_unique_parameters(model)
    
    print(f"Total parameters: {total_params / 1e6:.2f}M")
    print(f"Unique parameters: {unique_params / 1e6:.2f}M")
    print(f"Weight sharing ratio: {unique_params / total_params:.2%}")
    print()
    
    # Test forward pass
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    print(f"Testing forward pass with input shape: {input_ids.shape}")
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    print(f"Output logits shape: {outputs['logits'].shape}")
    print()
    
    # Memory estimation
    param_bytes = unique_params * 2  # FP16
    print(f"Estimated model size (FP16): {param_bytes / 1e9:.2f} GB")
    print(f"Estimated model size (INT8): {unique_params / 1e9:.2f} GB")
    print("=" * 60)
