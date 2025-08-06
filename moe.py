import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import math
from typing import Optional, Tuple, Union


class Expert(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class TopKRouter(nn.Module):
    def __init__(self, input_dim: int, num_experts: int, k: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.k = k
        self.router = nn.Linear(input_dim, num_experts)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        router_logits = self.router(x)  # (batch_size, seq_len, num_experts)
        
        # Get top k experts
        expert_weights, expert_indices = torch.topk(
            router_logits, k=self.k, dim=-1
        )
        expert_weights = F.softmax(expert_weights, dim=-1)
        return expert_weights, expert_indices, router_logits


class MoELayer(nn.Module):
    def __init__(
        self, 
        input_dim: int, 
        hidden_dim: int, 
        num_experts: int, 
        k: int = 2, 
        dropout: float = 0.1,
        use_aux_loss: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.k = k
        self.use_aux_loss = use_aux_loss

        # Create experts 
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, input_dim, dropout)  # output_dim should be input_dim for residual connection
            for _ in range(num_experts)
        ])

        # Create top k router
        self.router = TopKRouter(input_dim, num_experts, k)
        
        self._aux_loss = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len, d_model = x.shape
        
        # Flatten for expert routing
        x_flat = x.view(-1, d_model)  # (batch_size * seq_len, d_model)
        
        expert_weights, expert_indices, router_logits = self.router(x_flat)
        
        # Initialize output
        output = torch.zeros_like(x_flat)
        
        # Process each expert
        for expert_idx in range(self.num_experts):
            # Find tokens assigned to this expert
            expert_mask = (expert_indices == expert_idx).any(dim=-1)
            
            if expert_mask.sum() > 0:
                expert_tokens = x_flat[expert_mask]
                expert_output = self.experts[expert_idx](expert_tokens)
                
                # Get weights for this expert
                token_expert_weights = expert_weights[expert_mask]
                expert_positions = (expert_indices[expert_mask] == expert_idx).float()
                
                # Apply weighted combination
                for i in range(self.k):
                    mask_i = expert_indices[expert_mask][:, i] == expert_idx
                    if mask_i.sum() > 0:
                        weights_i = token_expert_weights[mask_i, i].unsqueeze(-1)
                        output[expert_mask][mask_i] += expert_output[mask_i] * weights_i
        
        # Reshape back to original shape
        output = output.view(batch_size, seq_len, d_model)
        
        aux_loss = None
        if self.use_aux_loss and self.training:
            aux_loss = self._compute_aux_loss(router_logits.view(batch_size, seq_len, -1))
        
        return output, aux_loss

    def _compute_aux_loss(self, router_logits: torch.Tensor) -> torch.Tensor:
        expert_probs = F.softmax(router_logits, dim=-1)
        mean_expert_probs = expert_probs.mean(dim=[0, 1])
        target_probs = torch.ones_like(mean_expert_probs) / self.num_experts

        aux_loss = F.kl_div(
            torch.log(mean_expert_probs + 1e-10),
            target_probs,
            reduction="batchmean"
        )
        return aux_loss


class MoETransformerBlock(nn.Module):
    """
    Transformer block with MoE layer.
    """
    def __init__(
        self, 
        d_model: int, 
        num_heads: int, 
        num_experts: int, 
        k: int = 2,
        dropout: float = 0.1,
        use_aux_loss: bool = True
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.k = k
        self.dropout = dropout
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.moe = MoELayer(d_model, d_model * 4, num_experts, k, dropout, use_aux_loss)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Self-attention with residual connection
        attn_output, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout_layer(attn_output))
        
        # MoE layer with residual connection
        moe_output, aux_loss = self.moe(x)
        x = self.norm2(x + self.dropout_layer(moe_output))
        
        return x, aux_loss


class MoETransformer(nn.Module):
    """
    Complete Transformer model with MoE layers.
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        num_experts: int = 8,
        k: int = 2,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        use_aux_loss: bool = True
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.k = k
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.use_aux_loss = use_aux_loss
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, d_model))

        # Transformer layers 
        self.layers = nn.ModuleList([
            MoETransformerBlock(d_model, num_heads, num_experts, k, dropout, use_aux_loss)
            for _ in range(num_layers)
        ])
        
        # Output layer
        self.output_layer = nn.Linear(d_model, vocab_size)
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len = x.shape

        # Token embeddings
        x = self.token_embedding(x)

        # Add positional encoding
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.dropout_layer(x)

        total_aux_loss = 0.0
        for layer in self.layers:
            x, aux_loss = layer(x, mask)
            if aux_loss is not None:
                total_aux_loss += aux_loss
        
        # Output projection
        logits = self.output_layer(x)

        return logits, total_aux_loss if self.use_aux_loss and self.training else None