"""encoding: utf-8
Vision Transformer (ViT) in PyTorch.
References:
[1] An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
    - https://arxiv.org/abs/2010.11929
"""

from typing import Optional
import torch
from torch import nn
from pydantic import BaseModel, Field, ConfigDict


class VitOutput(BaseModel):
    """Output of the Vision Transformer (ViT) model.
    Attributes:
        last_hidden_state: Last hidden state of the model.
    """
    
    model_config = ConfigDict(arbitrary_types_allowed=True)

    last_hidden_state: torch.Tensor = Field(
        ..., description="Last hidden state of the model."
    )


class VitForClassificationOutput(VitOutput):
    """Output of the Vision Transformer (ViT) model for classification.
    Attributes:
        logits: Logits for each class.
    """

    logits: torch.Tensor = Field(..., description="Logits for each class.")
    loss: Optional[torch.Tensor] = Field(None, description="Loss value if labels are provided.")


class AbsolutePositionalEmbedding(nn.Module):
    """Absolute positional embedding for Vision Transformer.
    Attributes:
        num_tokens: Number of tokens in the input sequence.
        embed_dim: Dimension of the embedding space.
    """

    def __init__(self, num_tokens: int, embed_dim: int):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for the positional embedding."""
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for absolute positional embedding.
        Args:
            x: Input tensor of shape (batch_size, num_tokens, embed_dim).
        Returns:
            Tensor of shape (batch_size, num_tokens, embed_dim) with positional embeddings added.
        """
        return x + self.pos_embedding


class PatchEmbedding(nn.Module):
    """Split image into patches and then embed them.
    Attributes:
        img_size: Size of the input image.
        patch_size: Size of the patches to be extracted from the image.
        in_chans: Number of input channels in the image.
        embed_dim: Dimension of the embedding space.
        patch_dropout: Dropout rate for the patch embeddings.
    """

    def __init__(
        self, img_size=224, patch_size=16, in_chans=3, embed_dim=1024, patch_dropout=0.1
    ):
        super().__init__()

        assert img_size % patch_size == 0, "Image size must be divisible by patch size."

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2
        self.patch_dropout = patch_dropout

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embedding = AbsolutePositionalEmbedding(
            self.num_patches + 1, embed_dim
        )
        self.linear = nn.Linear(in_chans * patch_size * patch_size, embed_dim, False)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for the linear layer."""
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass for patch embedding.
        Args:
            images: Input tensor of shape (batch_size, in_chans, img_size, img_size).
        Returns:
            Tensor of shape (batch_size, num_patches + 1, embed_dim).
        """
        b, c, h, w = images.shape
        assert (
            h == self.img_size and w == self.img_size
        ), f"Input image size ({h}*{w}) doesn't match model ({self.img_size}*{self.img_size})."

        images = images.reshape(
            b, c, self.grid_size, self.patch_size, self.grid_size, self.patch_size
        )
        patches = images.permute(0, 2, 4, 3, 5, 1).contiguous()
        patches = patches.view(
            b, self.num_patches, self.patch_size * self.patch_size * c
        )

        patches = self.linear(patches)
        patches = torch.cat([self.cls_token.expand(b, -1, -1), patches], dim=1)
        patches = self.pos_embedding(patches)

        return torch.dropout(patches, p=self.patch_dropout, train=self.training)


class SelfAttention(nn.Module):
    """Multi-head Self-attention mechanism for Vision Transformer.
    Attributes:
        embed_dim: Dimension of the embedding space.
        num_heads: Number of attention heads.
        dropout: Dropout rate for the attention weights.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        assert (
            self.head_dim * num_heads == embed_dim
        ), "embed_dim must be divisible by num_heads"

        self.w_q = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.w_k = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.w_v = nn.Linear(self.embed_dim, self.embed_dim, bias=False)

        self.output = nn.Linear(embed_dim, embed_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for the linear layers."""
        nn.init.xavier_uniform_(self.w_q.weight)
        nn.init.xavier_uniform_(self.w_k.weight)
        nn.init.xavier_uniform_(self.w_v.weight)
        nn.init.xavier_uniform_(self.output.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass for multi-head self-attention.
        Args:
            hidden_states: Input tensor of shape (batch_size, sequence_length, embed_dim).
        Returns:
            Tensor of shape (batch_size, sequence_length, embed_dim) after applying self-attention.
        """

        b, n, _ = hidden_states.shape

        # (batch_size, sequence_length, embed_dim) -> (batch_size, num_heads, sequence_length, head_dim)
        query = (
            self.w_q(hidden_states)
            .view(b, n, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # (batch_size, num_heads, sequence_length, head_dim) -> (batch_size, num_heads, sequence_length, head_dim)
        key = (
            self.w_k(hidden_states)
            .view(b, n, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # (batch_size, num_heads, sequence_length, head_dim) -> (batch_size, num_heads, sequence_length, head_dim)
        value = (
            self.w_v(hidden_states)
            .view(b, n, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # (batch_size, num_heads, sequence_length, sequence_length)
        scores = torch.matmul(query, key.transpose(-2, -1)) / (self.head_dim**0.5)
        scores = torch.softmax(scores, dim=-1)
        scores = torch.dropout(scores, p=self.dropout, train=self.training)

        # NOTE: i need to permute dim:1 and dim:2 (needs investigation)
        hidden_states = (
            torch.matmul(scores, value)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(b, n, self.embed_dim)
            .contiguous()
        )
        hidden_states = self.output(hidden_states)

        return hidden_states


class FeedForward(nn.Module):
    """Feed-forward network for Vision Transformer.
    Attributes:
        embed_dim: Dimension of the embedding space.
        hidden_dim: Dimension of the hidden layer.
        dropout: Dropout rate for the feed-forward network.
    """

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()

        self.fc1 = nn.Linear(embed_dim, hidden_dim, False)
        self.fc2 = nn.Linear(hidden_dim, embed_dim, False)
        self.dropout = dropout

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for the linear layers."""
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass for feed-forward network.
        Args:
            hidden_states: Input tensor of shape (batch_size, sequence_length, embed_dim).
        Returns:
            Tensor of shape (batch_size, sequence_length, embed_dim) after applying feed-forward network.
        """
        hidden_states = self.fc1(hidden_states)
        hidden_states = torch.relu(hidden_states)
        hidden_states = torch.dropout(
            hidden_states, p=self.dropout, train=self.training
        )
        hidden_states = self.fc2(hidden_states)

        return hidden_states


class TransformerBlock(nn.Module):
    """Transformer block for Vision Transformer.
    Attributes:
        embed_dim: Dimension of the embedding space.
        num_heads: Number of attention heads.
        hidden_dim: Dimension of the hidden layer in the feed-forward network.
        dropout: Dropout rate for the transformer block.
        layer_norm_eps: Epsilon for layer normalization.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        hidden_dim: int,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-6,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.attn = SelfAttention(embed_dim, num_heads, dropout)

        self.norm2 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.mlp = FeedForward(embed_dim, hidden_dim, dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass for transformer block.
        Args:
            hidden_states: Input tensor of shape (batch_size, sequence_length, embed_dim).
        Returns:
            Tensor of shape (batch_size, sequence_length, embed_dim) after applying transformer block.
        """

        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))

        return hidden_states


class ViTForClassification(nn.Module):
    """Vision Transformer (ViT) model for classification.
    Attributes:
        img_size: Size of the input image.
        patch_size: Size of the patches to be extracted from the image.
        in_chans: Number of input channels in the image.
        embed_dim: Dimension of the embedding space.
        num_layers: Number of transformer blocks.
        num_heads: Number of attention heads.
        hidden_dim: Dimension of the hidden layer in the feed-forward network.
        dropout: Dropout rate for the transformer blocks.
        layer_norm_eps: Epsilon for layer normalization.
    """

    def __init__(
        self,
        n_classes: int,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 1024,
        num_layers: int = 12,
        num_heads: int = 8,
        hidden_dim: int = 1536,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-6,
        **kwargs
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim, patch_dropout=dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim, num_heads, hidden_dim, dropout, layer_norm_eps
                )
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)

        self.classifier = nn.Linear(embed_dim, n_classes, bias=False)

    def forward(self, images: torch.Tensor, labels: torch.Tensor = None) -> VitForClassificationOutput:
        """Forward pass for Vision Transformer.
        Args:
            images: Input tensor of shape (batch_size, in_chans, img_size, img_size).
            labels: Ground truth labels for the images.
        Returns:
            VitForClassificationOutput containing the logits and loss.
        """

        hidden_states = self.patch_embed(images)

        for block in self.blocks:
            hidden_states = block(hidden_states)

        hidden_states = self.norm(hidden_states)

        last_hidden_states = hidden_states[:, 0]

        logits = self.classifier(last_hidden_states)
        
        loss = None
        
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
            
        return VitForClassificationOutput(
            last_hidden_state=last_hidden_states,
            logits=logits,
            loss=loss
        )
