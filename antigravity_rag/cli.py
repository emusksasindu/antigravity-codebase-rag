import asyncio
import os
import sys
import time
from pathlib import Path
import click

from .pipeline import CodebaseRAGPipeline
from .sdk_agent import CodebaseRAGAgent


@click.group()
def cli():
    """Antigravity Codebase RAG - Progressive vector and semantic search CLI."""
    pass


@cli.command("index")
@click.argument("path", default=".", type=click.Path(exists=True, file_okay=False))
@click.option("--force", is_flag=True, help="Purge existing index and rebuild from scratch.")
def index_cmd(path: str, force: bool):
    """Index or progressively update a codebase."""
    pipeline = CodebaseRAGPipeline()
    codebase_path = Path(path).resolve()
    click.echo(f"[INDEXING] Scanning and indexing: {codebase_path} (force={force})...")
    if force:
        summary = pipeline.reset_index(codebase_path)
    else:
        summary = pipeline.index_codebase(codebase_path, force_full=False)
    click.echo(summary.format_text())


def _safe_echo(text: str, **kwargs):
    encoding = sys.stdout.encoding or "utf-8"
    safe_text = text.encode(encoding, errors="replace").decode(encoding)
    click.echo(safe_text, **kwargs)


@cli.command("search")
@click.argument("query")
@click.option("--path", "-p", default=".", help="Codebase directory (default: current directory).")
@click.option("--top", "-k", default=6, type=int, help="Number of results to return.")
@click.option("--mode", "-m", default="hybrid", type=click.Choice(["hybrid", "vector", "symbol"]), help="Search mode.")
@click.option("--filter", "-f", "file_pattern", default="", help="Optional file glob/extension/folder filter (e.g. '*.py').")
def search_cmd(query: str, path: str, top: int, mode: str, file_pattern: str):
    """Search the codebase for code symbols, functions, or semantic concepts."""
    pipeline = CodebaseRAGPipeline()
    codebase_path = Path(path).resolve()

    results = pipeline.search(
        query=query,
        codebase_dir=codebase_path,
        top_k=top,
        mode=mode,
        file_pattern=file_pattern or None,
        auto_sync=True,
    )
    if not results:
        click.echo(f"No results found for query: '{query}'")
        return

    click.echo(f"\n[SEARCH] Found {len(results)} matches for '{query}' [{mode} mode]:\n")
    for i, res in enumerate(results, 1):
        scope_info = f" [{res.scope}]" if res.scope else ""
        click.secho(
            f"[{i}] {res.file_path}:{res.start_line}-{res.end_line}{scope_info} (score: {res.score:.4f})",
            fg="cyan",
            bold=True,
        )
        if res.symbols:
            click.secho(f"    Symbols: {', '.join(res.symbols)}", fg="yellow")
        click.echo("    " + "-" * 60)
        numbered_lines = res.format_numbered_code().splitlines()
        for line in numbered_lines[:20]:
            _safe_echo(f"    {line}")
        if len(numbered_lines) > 20:
            click.echo("    ...")
        click.echo()


@cli.command("map")
@click.option("--path", "-p", default=".", help="Codebase directory.")
@click.option("--filter", "-f", "file_pattern", default="", help="Optional file glob/extension/folder filter.")
def map_cmd(path: str, file_pattern: str):
    """Generate a structural Repository Map (files, classes, functions, line numbers)."""
    pipeline = CodebaseRAGPipeline()
    codebase_path = Path(path).resolve()
    _safe_echo(pipeline.get_repo_map(codebase_dir=codebase_path, file_pattern=file_pattern or None))


@cli.command("symbol")
@click.argument("symbol_name")
@click.option("--path", "-p", default=".", help="Codebase directory.")
@click.option("--no-usages", is_flag=True, help="Skip searching for call sites / references.")
def symbol_cmd(symbol_name: str, path: str, no_usages: bool):
    """Look up exact definition and codebase usages of a class, function, or method."""
    pipeline = CodebaseRAGPipeline()
    codebase_path = Path(path).resolve()
    _safe_echo(
        pipeline.lookup_symbol(
            symbol_name=symbol_name,
            codebase_dir=codebase_path,
            include_usages=not no_usages,
        )
    )


@cli.command("status")
@click.option("--path", "-p", default=".", help="Codebase directory.")
def status_cmd(path: str):
    """Check index status and change detection state."""
    pipeline = CodebaseRAGPipeline()
    codebase_path = Path(path).resolve()
    status = pipeline.get_status(codebase_path)

    status_color = "green" if status["is_in_sync"] else "yellow"
    click.secho(f"\nCodebase: {status['codebase_path']}", bold=True)
    click.secho(f"Index State: {'IN SYNC' if status['is_in_sync'] else 'OUT OF SYNC (Changes Pending)'}", fg=status_color, bold=True)
    click.echo(f"- Hardware Engine: {status['hardware_device']}")
    click.echo(f"- Total Source Files: {status['total_files']}")
    click.echo(f"- Indexed Files in DB: {status['indexed_files']}")
    click.echo(f"- Total Vector Chunks: {status['total_chunks']}")
    click.echo(f"- Pending Added: {status['pending_added']}")
    click.echo(f"- Pending Modified: {status['pending_modified']}")
    click.echo(f"- Pending Deleted: {status['pending_deleted']}")
    click.echo(f"- Storage: {status['storage_path']}\n")


@cli.command("watch")
@click.option("--path", "-p", default=".", help="Codebase directory to watch.")
@click.option("--interval", "-i", default=3, type=int, help="Polling interval in seconds.")
def watch_cmd(path: str, interval: int):
    """Watch codebase for changes and automatically perform progressive embedding updates."""
    pipeline = CodebaseRAGPipeline()
    codebase_path = Path(path).resolve()
    click.echo(f"[WATCH] Watching codebase '{codebase_path}' for changes every {interval}s (Ctrl+C to stop)...")

    # Initial index
    pipeline.index_codebase(codebase_path)

    try:
        while True:
            time.sleep(interval)
            status = pipeline.get_status(codebase_path)
            if not status["is_in_sync"]:
                click.secho(f"[{time.strftime('%H:%M:%S')}] Detected changes! Updating index...", fg="yellow")
                summary = pipeline.index_codebase(codebase_path)
                click.secho(f"[{time.strftime('%H:%M:%S')}] {summary.format_text()}", fg="green")
    except KeyboardInterrupt:
        click.echo("\nStopped watching.")


@cli.command("ask")
@click.argument("question")
@click.option("--path", "-p", default=".", help="Codebase directory.")
def ask_cmd(question: str, path: str):
    """Ask a question about the codebase to an Antigravity SDK Agent."""
    codebase_path = Path(path).resolve()
    agent = CodebaseRAGAgent(codebase_path)
    click.echo(f"[AGENT] Antigravity Agent analyzing: {question}\n")

    async def _run():
        try:
            async for token in agent.query_stream(question):
                sys.stdout.write(token)
                sys.stdout.flush()
            print()
        except Exception as e:
            click.secho(f"\n[Agent note: {e}]", fg="red")

    asyncio.run(_run())


if __name__ == "__main__":
    cli()
