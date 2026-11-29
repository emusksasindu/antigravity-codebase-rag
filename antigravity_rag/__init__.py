"""
Antigravity RAG - High-Speed Progressive Codebase RAG Pipeline for Google Antigravity.
"""

__version__ = "0.1.0"

from .branch_inspector import BranchInspectionResult, BranchInspector
from .config import RAGConfig
from .pipeline import CodebaseRAGPipeline

__all__ = ["BranchInspectionResult", "BranchInspector", "CodebaseRAGPipeline", "RAGConfig"]
