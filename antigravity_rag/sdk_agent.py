import asyncio
import os
import sys
from pathlib import Path
from typing import AsyncGenerator, Optional

from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig

from .pipeline import CodebaseRAGPipeline


class CodebaseRAGAgent:
    """
    Antigravity SDK Agent equipped with High-Speed Progressive RAG tools
    for deep architectural reasoning and codebase QA.
    """

    def __init__(self, codebase_path: Optional[str | Path] = None):
        self.codebase_path = Path(codebase_path or os.getcwd()).resolve()
        self.pipeline = CodebaseRAGPipeline()

    def _build_tools(self):
        target_path = self.codebase_path
        rag_pipeline = self.pipeline

        def rag_search(query: str, search_mode: str = "hybrid", file_pattern: str = "") -> str:
            """Searches the indexed codebase for semantic concepts, functions, classes, or code symbols.

            Args:
                query: Search query string (e.g. 'class VectorStore' or 'how are embeddings generated').
                search_mode: 'hybrid' (vector + keyword), 'vector' (semantic only), or 'symbol' (exact keyword).
                file_pattern: Optional glob or extension filter (e.g. '*.py', 'tests/*').
            """
            results = rag_pipeline.search(
                query=query,
                codebase_dir=target_path,
                top_k=6,
                mode=search_mode,
                file_pattern=file_pattern or None,
                auto_sync=True,
            )
            return rag_pipeline.format_search_results(results, query=query, file_pattern=file_pattern or None)

        def rag_repo_map(file_pattern: str = "") -> str:
            """Returns a structural Repository Map of files, classes, and function signatures with line numbers."""
            return rag_pipeline.get_repo_map(codebase_dir=target_path, file_pattern=file_pattern or None)

        def rag_symbol_lookup(symbol_name: str, include_usages: bool = True) -> str:
            """Locates exact definition(s) and call sites of a class, function, or method across the codebase."""
            return rag_pipeline.lookup_symbol(
                symbol_name=symbol_name,
                codebase_dir=target_path,
                include_usages=include_usages,
            )

        def rag_sync() -> str:
            """Progressively updates the codebase vector index by detecting modified or added files."""
            summary = rag_pipeline.index_codebase(target_path, force_full=False)
            return summary.format_text()

        def rag_status() -> str:
            """Checks the index status, file count, and sync state for the active codebase."""
            status = rag_pipeline.get_status(target_path)
            return (
                f"Codebase: {target_path}\n"
                f"Total Chunks: {status['total_chunks']}\n"
                f"Indexed Files: {status['indexed_files']}\n"
                f"In Sync: {status['is_in_sync']}"
            )

        return [rag_search, rag_repo_map, rag_symbol_lookup, rag_sync, rag_status]

    async def query(self, question: str) -> str:
        """Asks a question to the Antigravity Agent with RAG grounding."""
        tools = self._build_tools()
        system_instructions = (
            f"You are an expert pair programmer and software architect analyzing the codebase at `{self.codebase_path}`.\n"
            "You have access to high-speed RAG tools: `rag_repo_map`, `rag_search`, `rag_symbol_lookup`, `rag_sync`, and `rag_status`.\n"
            "Always search the codebase using `rag_search`, `rag_repo_map`, or `rag_symbol_lookup` to verify code structures before answering.\n"
            "Provide concise, precise answers with file paths and line numbers."
        )

        config = LocalAgentConfig(
            system_instructions=system_instructions,
            capabilities=CapabilitiesConfig(),
            tools=tools,
        )

        tokens: list[str] = []
        async with Agent(config) as agent:
            response = await agent.chat(question)
            async for token in response:
                tokens.append(token)

        return "".join(tokens)

    async def query_stream(self, question: str) -> AsyncGenerator[str, None]:
        """Streams response tokens from the Antigravity Agent."""
        tools = self._build_tools()
        system_instructions = (
            f"You are an expert pair programmer and software architect analyzing the codebase at `{self.codebase_path}`.\n"
            "You have access to high-speed RAG tools: `rag_search`, `rag_sync`, and `rag_status`.\n"
            "Always search the codebase using `rag_search` to verify code structures before answering."
        )

        config = LocalAgentConfig(
            system_instructions=system_instructions,
            capabilities=CapabilitiesConfig(),
            tools=tools,
        )

        async with Agent(config) as agent:
            response = await agent.chat(question)
            async for token in response:
                yield token


async def main():
    if len(sys.argv) < 2:
        print("Usage: python -m antigravity_rag.sdk_agent 'Your question about the codebase'")
        return

    question = " ".join(sys.argv[1:])
    agent = CodebaseRAGAgent()
    print(f"🤖 Antigravity SDK Agent querying codebase for: {question}\n")
    try:
        async for token in agent.query_stream(question):
            sys.stdout.write(token)
            sys.stdout.flush()
        print()
    except Exception as e:
        print(f"\n[Agent note: {e}]")


if __name__ == "__main__":
    asyncio.run(main())
