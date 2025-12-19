"""Test script for AgentCore-400M model."""

import torch
from agentcore_model import AgentCoreForCausalLM, count_unique_parameters
from agentcore_config import AGENTCORE_400M

print("=" * 50)
print("AgentCore-400M Model Test")
print("=" * 50)

# Create model
print("Creating model...")
model = AgentCoreForCausalLM(AGENTCORE_400M)

# Count parameters
unique = count_unique_parameters(model)
print(f"Unique parameters: {unique / 1e6:.1f}M")
print(f"Model size (FP16): {unique * 2 / 1e9:.2f} GB")
print(f"Model size (INT8): {unique / 1e9:.2f} GB")

# Test forward pass
print("\nTesting forward pass...")
x = torch.randint(0, 1000, (1, 128))
with torch.no_grad():
    out = model(x)

print(f"Input shape: {x.shape}")
print(f"Output logits shape: {out['logits'].shape}")
print("\n✅ Forward pass successful!")
print("=" * 50)
