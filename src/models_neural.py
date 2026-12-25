"""Shared Member 2 entry point exposing neural models for M3 (LIME) and M4 (ELI5)."""

from src.bilstm_model import BiLSTMClassifier
from src.transformer_model import TransformerClassifier

__all__ = ["BiLSTMClassifier", "TransformerClassifier"]
