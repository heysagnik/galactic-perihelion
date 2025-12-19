"""
AgentCore-400M Model Configuration

"""

from dataclasses import dataclass, field
from typing import List, Optional, Literal


@dataclass
class AgentCoreConfig:
    """Configuration for AgentCore-400M model."""
    
    # Model dimensions
    vocab_size: int = 50304          # Efficient, divisible by 64
    hidden_size: int = 1280          # Thin but capable
    intermediate_size: int = 3584    # 2.8x hidden (SwiGLU optimized)
    num_layers: int = 32             # Deep for reasoning
    num_attention_heads: int = 16    # 80 dim per head
    num_kv_heads: int = 4            # 4:1 GQA ratio
    head_dim: int = 80               # hidden_size // num_attention_heads
    
    # Position encoding
    max_position_embeddings: int = 16384
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None
    
    # Normalization
    rms_norm_eps: float = 1e-6
    
    # Embeddings
    tie_word_embeddings: bool = True
    
    # Attention configuration
    attention_dropout: float = 0.0
    attention_bias: bool = False
    
    # Hybrid Sparse-Dense Attention
    use_sparse_attention: bool = True
    sparse_attention_layers: List[int] = field(
        default_factory=lambda: list(range(8, 24))  # Layers 9-24 (0-indexed: 8-23)
    )
    sparse_window_size: int = 512
    sparse_global_tokens: int = 64
    
    # Block-wise Weight Sharing
    use_weight_sharing: bool = True
    weight_sharing_groups: int = 16  # 32 layers / 2 = 16 groups
    
    # Selective MoE
    use_moe: bool = True
    moe_layers: List[int] = field(
        default_factory=lambda: [15, 19, 23, 27]  # Layers 16, 20, 24, 28 (0-indexed)
    )
    num_experts: int = 4
    experts_per_token: int = 1
    expert_capacity_factor: float = 1.25
    
    # Activation
    hidden_act: str = "silu"
    
    # Special tokens
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    
    # Initialization
    initializer_range: float = 0.02
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        assert self.hidden_size % self.num_attention_heads == 0, \
            "hidden_size must be divisible by num_attention_heads"
        assert self.num_attention_heads % self.num_kv_heads == 0, \
            "num_attention_heads must be divisible by num_kv_heads"
        self.head_dim = self.hidden_size // self.num_attention_heads
        
        # Validate MoE layers are within bounds
        if self.use_moe:
            for layer_idx in self.moe_layers:
                assert 0 <= layer_idx < self.num_layers, \
                    f"MoE layer {layer_idx} is out of bounds"
    
    def get_num_params(self, include_embeddings: bool = True) -> int:
        """Calculate total number of parameters."""
        # Embedding parameters
        embed_params = self.vocab_size * self.hidden_size
        if self.tie_word_embeddings:
            embed_total = embed_params  # Shared
        else:
            embed_total = embed_params * 2  # Input + output
        
        # Per-layer attention parameters
        # Q: hidden_size -> hidden_size
        # K: hidden_size -> head_dim * num_kv_heads
        # V: hidden_size -> head_dim * num_kv_heads
        # O: hidden_size -> hidden_size
        q_params = self.hidden_size * self.hidden_size
        kv_params = 2 * self.hidden_size * (self.head_dim * self.num_kv_heads)
        o_params = self.hidden_size * self.hidden_size
        attn_params = q_params + kv_params + o_params
        
        # Per-layer FFN parameters (SwiGLU: gate + up + down)
        ffn_params = 3 * self.hidden_size * self.intermediate_size
        
        # Per-layer norm parameters (2 RMSNorm per layer)
        norm_params = 2 * self.hidden_size
        
        # Calculate for each layer
        total_layer_params = 0
        
        for layer_idx in range(self.num_layers):
            # Check if this layer shares weights with previous
            if self.use_weight_sharing and layer_idx % 2 == 1:
                # Odd layers share with previous, skip
                continue
            
            # Attention params
            total_layer_params += attn_params
            
            # FFN params (or MoE)
            if self.use_moe and layer_idx in self.moe_layers:
                # MoE: num_experts * ffn_params + router
                total_layer_params += self.num_experts * ffn_params
                total_layer_params += self.hidden_size * self.num_experts  # Router
            else:
                total_layer_params += ffn_params
            
            # Norm params
            total_layer_params += norm_params
        
        # Final norm
        total_layer_params += self.hidden_size
        
        if include_embeddings:
            return embed_total + total_layer_params
        return total_layer_params
    
    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_')
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "AgentCoreConfig":
        """Create config from dictionary."""
        return cls(**config_dict)


# Preset configurations
AGENTCORE_400M = AgentCoreConfig()

AGENTCORE_400M_SIMPLE = AgentCoreConfig(
    use_sparse_attention=False,
    use_weight_sharing=False,
    use_moe=False,
)

AGENTCORE_200M = AgentCoreConfig(
    hidden_size=1024,
    intermediate_size=2816,
    num_layers=24,
    num_attention_heads=16,
    num_kv_heads=4,
    moe_layers=[11, 15, 19, 23],
    sparse_attention_layers=list(range(6, 18)),
)


if __name__ == "__main__":
    # Print configuration summary
    config = AGENTCORE_400M
    print("=" * 50)
    print("AgentCore-400M Configuration")
    print("=" * 50)
    print(f"Vocabulary size: {config.vocab_size:,}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Intermediate size: {config.intermediate_size}")
    print(f"Num layers: {config.num_layers}")
    print(f"Attention heads: {config.num_attention_heads}")
    print(f"KV heads (GQA): {config.num_kv_heads}")
    print(f"Head dim: {config.head_dim}")
    print(f"Max context: {config.max_position_embeddings:,}")
    print()
    print("Innovations:")
    print(f"  Sparse attention: {config.use_sparse_attention}")
    print(f"  Weight sharing: {config.use_weight_sharing}")
    print(f"  MoE layers: {config.use_moe} ({config.moe_layers if config.use_moe else 'N/A'})")
    print()
    print(f"Estimated parameters: {config.get_num_params() / 1e6:.1f}M")
    print("=" * 50)
