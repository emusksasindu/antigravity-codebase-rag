import tempfile
import time
from pathlib import Path

from antigravity_rag.chunker import CodeChunk, SmartCodeChunker
from antigravity_rag.config import RAGConfig
from antigravity_rag.hybrid_search import HybridSearcher
from antigravity_rag.mcp_server import codebase_rag_inspect_branches, codebase_rag_search
from antigravity_rag.pipeline import CodebaseRAGPipeline
from antigravity_rag.progressive_tracker import ProgressiveTracker


def test_multilang_ast_chunking_and_contextual_headers():
    """Unit test: Multi-language brace-balanced AST parser, scope stacking, calls/imports, and Contextual Retrieval headers."""
    config = RAGConfig()
    chunker = SmartCodeChunker(config)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ts_file = root / "auth_controller.ts"
        ts_file.write_text(
            """import { JwtService } from './jwt_service';
import { AuditLogger } from './audit_logger';

export class AuthController {
    private jwt: JwtService;

    async loginUser(username: string, passwordHash: string): Promise<string> {
        AuditLogger.recordLogin(username);
        return this.jwt.issueToken(username);
    }

    verifySession(token: string): boolean {
        return this.jwt.validateToken(token);
    }
}

export const hashUserPassword = async (rawPassword: string) => {
    return AuditLogger.hashSecret(rawPassword);
};
""",
            encoding="utf-8",
        )

        outlines = chunker.extract_file_outline(ts_file, "src/auth_controller.ts")
        names_and_kinds = {(o.name, o.kind, o.parent) for o in outlines}
        assert ("AuthController", "class", "") in names_and_kinds
        assert ("loginUser", "method", "AuthController") in names_and_kinds
        assert ("verifySession", "method", "AuthController") in names_and_kinds
        assert ("hashUserPassword", "function", "") in names_and_kinds

        # Verify exact end_line detection for the class block
        cls_outline = next(o for o in outlines if o.name == "AuthController")
        assert cls_outline.end_line > cls_outline.start_line + 5

        chunks = chunker.chunk_file(ts_file, "src/auth_controller.ts")
        assert len(chunks) >= 1
        full_symbols = [s for c in chunks for s in c.symbols]
        assert "AuthController" in full_symbols
        assert "AuthController.loginUser" in full_symbols
        assert "hashUserPassword" in full_symbols

        # Verify Contextual Retrieval header enrichment and calls/imports extraction
        first_chunk = chunks[0]
        assert "Module: src > auth_controller.ts" in first_chunk.embed_text
        assert "Imports:" in first_chunk.embed_text
        assert "Calls:" in first_chunk.embed_text
        assert len(first_chunk.imports) > 0
        assert len(first_chunk.calls) > 0


def test_prefiltered_search_guarantees_scoped_results():
    """Unit test: Pre-filtering in VectorStore and LexicalStore never drops scoped matches even when >30 noise chunks exist."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        noise_dir = root / "noise"
        noise_dir.mkdir()

        # Create 35 distinct files in noise/ that match 'execute_ledger_posting'
        for i in range(35):
            (noise_dir / f"worker_{i}.py").write_text(
                f"""def execute_ledger_posting_{i}(payload: dict) -> bool:
    \"\"\"Noise worker {i} for execute_ledger_posting batch job.\"\"\"
    return bool(payload.get("ok_{i}"))
""",
                encoding="utf-8",
            )

        target_dir = root / "core_accounting"
        target_dir.mkdir()
        (target_dir / "journal.py").write_text(
            """def execute_ledger_posting(entry_id: str) -> dict:
    \"\"\"Core accounting journal ledger posting implementation.\"\"\"
    return {"entry_id": entry_id, "status": "POSTED"}
""",
            encoding="utf-8",
        )

        pipeline = CodebaseRAGPipeline()
        pipeline.index_codebase(root)

        # Search with file_pattern="core_accounting/*" and small top_k=2
        scoped_hybrid = pipeline.search(
            "execute_ledger_posting",
            codebase_dir=root,
            top_k=2,
            mode="hybrid",
            file_pattern="core_accounting/*",
        )
        assert len(scoped_hybrid) == 1
        assert scoped_hybrid[0].file_path == "core_accounting/journal.py"

        scoped_vector = pipeline.search(
            "execute_ledger_posting",
            codebase_dir=root,
            top_k=2,
            mode="vector",
            file_pattern="core_accounting/*",
        )
        assert len(scoped_vector) == 1
        assert scoped_vector[0].file_path == "core_accounting/journal.py"

        scoped_lexical = pipeline.search(
            "execute_ledger_posting",
            codebase_dir=root,
            top_k=2,
            mode="symbol",
            file_pattern="core_accounting/*",
        )
        assert len(scoped_lexical) == 1
        assert scoped_lexical[0].file_path == "core_accounting/journal.py"


def test_query_expansion_and_late_interaction_reranker():
    """Unit test: Code query expansion and Stage-2 Late-Interaction Structural Reranker."""
    expanded = HybridSearcher.expand_code_query("validateUserJwtToken snake_case_helper")
    assert "validate" in expanded
    assert "user" in expanded
    assert "jwt" in expanded
    assert "token" in expanded
    assert "snake" in expanded
    assert "helper" in expanded

    sig_chunk = CodeChunk(
        chunk_id="auth.py:0",
        file_path="auth.py",
        start_line=1,
        end_line=10,
        language="python",
        symbols=["validate_user_jwt_token"],
        raw_code="def validate_user_jwt_token(token: str) -> bool:\n    return True\n",
        embed_text="def validate_user_jwt_token(token: str) -> bool:\n    return True\n",
        scope="def validate_user_jwt_token",
        signatures=["def validate_user_jwt_token(token: str) -> bool:"],
    )
    weak_chunk = CodeChunk(
        chunk_id="notes.py:0",
        file_path="notes.py",
        start_line=1,
        end_line=10,
        language="python",
        symbols=["helper"],
        raw_code="def helper():\n    # token is checked somewhere else\n    return False\n",
        embed_text="def helper():\n    return False\n",
        scope="def helper",
        signatures=["def helper():"],
    )

    q_tokens = ["validate", "user", "jwt", "token"]
    score_strong = HybridSearcher._late_interaction_rerank_score(
        "validate user jwt token", sig_chunk, q_tokens, structural_sim=0.75
    )
    score_weak = HybridSearcher._late_interaction_rerank_score(
        "validate user jwt token", weak_chunk, q_tokens, structural_sim=0.60
    )
    assert score_strong > score_weak * 2.5


def test_o1_symbol_lookup_and_comment_filtering():
    """Unit test: O(1) inverted symbol lookup and comment false-positive filtering in call sites."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "engine.py").write_text(
            """class RiskEngine:
    def evaluate_portfolio_risk(self, portfolio_id: str) -> float:
        return 0.42
""",
            encoding="utf-8",
        )
        (root / "caller.py").write_text(
            """from engine import RiskEngine

# evaluate_portfolio_risk("commented_out_should_be_ignored")
// evaluate_portfolio_risk("js_comment_should_be_ignored")

def run_check():
    eng = RiskEngine()
    return eng.evaluate_portfolio_risk("port_123")
""",
            encoding="utf-8",
        )

        pipeline = CodebaseRAGPipeline()
        pipeline.index_codebase(root)

        # Verify O(1) inverted index in VectorStore directly
        exact, _ = pipeline._vector_store.lookup_symbol_chunks("RiskEngine.evaluate_portfolio_risk")
        assert len(exact) == 1
        assert exact[0].file_path == "engine.py"

        # Verify lookup_symbol output excludes comment lines
        report = pipeline.lookup_symbol("evaluate_portfolio_risk", codebase_dir=root, include_usages=True)
        assert "engine.py" in report
        assert "caller.py:8" in report
        assert "commented_out_should_be_ignored" not in report
        assert "js_comment_should_be_ignored" not in report


def test_pagerank_dependency_graph_repo_map():
    """Unit test: Graph-RAG PageRank centrality ranks architecturally central files highest."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "z_core_vault.py").write_text(
            """class CryptoVault:
    def decrypt_secret(self, key: str) -> str:
        return key
""",
            encoding="utf-8",
        )
        for idx in range(1, 5):
            (root / f"a_consumer_{idx}.py").write_text(
                f"""from z_core_vault import CryptoVault

def service_action_{idx}():
    vault = CryptoVault()
    return vault.decrypt_secret("k_{idx}")
""",
                encoding="utf-8",
            )

        pipeline = CodebaseRAGPipeline()
        pipeline.index_codebase(root)

        rel_files = ["z_core_vault.py"] + [f"a_consumer_{i}.py" for i in range(1, 5)]
        scores = pipeline._compute_file_pagerank(rel_files)
        # z_core_vault.py is imported and called by all 4 consumer files, so it must have highest PageRank
        for i in range(1, 5):
            assert scores["z_core_vault.py"] > scores[f"a_consumer_{i}.py"]

        # When max_files=1, get_repo_map should surface z_core_vault.py first despite alphabetical 'z_'
        top_map = pipeline.get_repo_map(codebase_dir=root, max_files=1)
        assert "z_core_vault.py" in top_map
        assert "CryptoVault" in top_map


def test_batch_search_and_compact_formatting():
    """Unit test: Batch multi-query search (search_batch and MCP '||') and compact/token-budgeted formatting."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "billing.py").write_text(
            """def create_invoice(customer_id: str, total: float) -> dict:
    return {"customer_id": customer_id, "total": total}
""",
            encoding="utf-8",
        )
        (root / "shipping.py").write_text(
            """def dispatch_shipment(order_id: str, carrier: str) -> bool:
    return True
""",
            encoding="utf-8",
        )

        pipeline = CodebaseRAGPipeline()
        batch_res = pipeline.search_batch(
            ["create_invoice", "dispatch_shipment"],
            codebase_dir=root,
            top_k=2,
        )
        assert "create_invoice" in batch_res
        assert "dispatch_shipment" in batch_res
        assert batch_res["create_invoice"][0].file_path == "billing.py"
        assert batch_res["dispatch_shipment"][0].file_path == "shipping.py"

        # Test compact mode formatting (signatures & links without full code dump)
        compact_md = pipeline.format_search_results(
            batch_res["create_invoice"], query="create_invoice", compact=True
        )
        assert "billing.py" in compact_md
        assert "Signatures:" in compact_md
        assert "```python" not in compact_md

        # Test MCP tool '||' batch query integration
        mcp_out = codebase_rag_search(
            query="create_invoice || dispatch_shipment",
            codebase_path=str(root),
            top_k=4,
        )
        assert "billing.py" in mcp_out
        assert "shipping.py" in mcp_out
        assert "---" in mcp_out


def test_xxhash_orjson_persistence_and_sync_cooldown():
    """Unit test: xxhash content hashing, orjson persistence of calls/imports, and live modification sync."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        f1 = root / "mod.py"
        f1.write_text("def alpha_fn():\n    return 1\n", encoding="utf-8")

        h1 = ProgressiveTracker.compute_sha256(f1)
        assert len(h1) >= 16

        pipeline = CodebaseRAGPipeline()
        pipeline.index_codebase(root)
        assert "Zero-Vector" in pipeline.embedding_provider.active_device
        assert not (pipeline._resolve_storage_dir(root) / "vectors.npy").exists()

        # Reload from disk into a fresh pipeline instance to verify orjson round-trip
        pipeline2 = CodebaseRAGPipeline()
        assert pipeline2.load_index(root) is True
        assert len(pipeline2._vector_store.chunks) == 1
        assert "alpha_fn" in pipeline2._vector_store.symbol_to_indices

        # Modify file after brief pause and verify search auto-sync detects it
        time.sleep(0.05)
        f1.write_text("def alpha_fn():\n    return 1\n\ndef beta_fn():\n    return alpha_fn()\n", encoding="utf-8")
        res = pipeline2.search("beta_fn", codebase_dir=root)
        assert len(res) > 0
        assert "beta_fn" in res[0].symbols


def test_strict_inline_char_budget_and_cursor_navigation():
    """Unit test: Strict <5500 char inline budget, overflow chunk:<id> pointers, and @page:N cursor pagination."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for idx in range(12):
            body_lines = "\n".join(
                [f"    step_{line_i} = payload.get('key_{idx}_{line_i}', {line_i}) * 2" for line_i in range(25)]
            )
            (root / f"service_module_{idx:02d}.py").write_text(
                f"""def process_order_workflow_{idx:02d}(payload: dict) -> dict:
    \"\"\"Handles enterprise order workflow stage {idx:02d} with validation.\"\"\"
{body_lines}
    return {{"stage": {idx}, "result": step_0}}
""",
                encoding="utf-8",
            )

        pipeline = CodebaseRAGPipeline()
        pipeline.index_codebase(root)

        # 1. Request top_k=10 large chunks -> output MUST be strictly < 5500 chars and include Overflow Pointers
        results = pipeline.search("process_order_workflow", codebase_dir=root, top_k=10)
        assert len(results) >= 6
        formatted = pipeline.format_search_results(results, query="process_order_workflow")
        assert len(formatted) < 5500, f"Expected < 5500 chars, got {len(formatted)}"
        assert "Overflow Matches" in formatted
        assert "chunk:" in formatted
        assert "@page:2" in formatted

        # 2. Direct O(1) in-memory jump to an overflow chunk via query="chunk:<chunk_id>"
        overflow_cid = results[-1].chunk_id
        direct_hit = pipeline.search(f"chunk:{overflow_cid}", codebase_dir=root)
        assert len(direct_hit) == 1
        assert direct_hit[0].chunk_id == overflow_cid
        assert direct_hit[0].file_path == results[-1].file_path

        # 3. Cursor pagination via "@page:2"
        page1 = pipeline.search("process_order_workflow", codebase_dir=root, top_k=3)
        page2 = pipeline.search("process_order_workflow @page:2", codebase_dir=root, top_k=3)
        assert len(page1) == 3
        assert len(page2) == 3
        assert page1[0].chunk_id != page2[0].chunk_id

        # 4. Repo map under strict < 5500 char budget with @page:2 support
        repo_map_out = pipeline.get_repo_map(codebase_dir=root, max_chars=1800)
        assert len(repo_map_out) < 5500
        assert "Next Repo Map Hops" in repo_map_out
        assert "@page:2" in repo_map_out
        repo_map_page2 = pipeline.get_repo_map(codebase_dir=root, file_pattern="@page:2", max_chars=1800)
        assert "[Page 2]" in repo_map_page2


def test_graph_hop_navigation_and_legacy_backfill():
    """Unit test: 1-Hop Call-Graph navigation (Calls / Called By, graph:<symbol>) and legacy index auto-backfill."""
    import json

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "ledger.py").write_text(
            """def write_ledger_entry(account_id: str, amount: float) -> str:
    \"\"\"Persists an immutable ledger entry.\"\"\"
    return f"LEDGER:{account_id}:{amount}"
""",
            encoding="utf-8",
        )
        (root / "billing.py").write_text(
            """from ledger import write_ledger_entry

def execute_billing_cycle(customer_id: str, total: float) -> dict:
    \"\"\"Runs customer billing cycle and posts to ledger.\"\"\"
    tx_ref = write_ledger_entry(customer_id, total)
    return {"customer": customer_id, "tx": tx_ref}
""",
            encoding="utf-8",
        )
        (root / "controller.py").write_text(
            """from billing import execute_billing_cycle

def handle_checkout_endpoint(req: dict) -> dict:
    \"\"\"HTTP controller calling execute_billing_cycle.\"\"\"
    return execute_billing_cycle(req["user"], req["amount"])
""",
            encoding="utf-8",
        )

        pipeline = CodebaseRAGPipeline()
        pipeline.index_codebase(root)

        # 1. Search for 'execute_billing_cycle' -> Next Graph Hops footer must link both callee (write_ledger_entry) and caller (controller.py)
        res = pipeline.search("execute_billing_cycle", codebase_dir=root, top_k=1)
        formatted = pipeline.format_search_results(res, query="execute_billing_cycle")
        assert len(formatted) < 5500
        assert "Next Graph Hops" in formatted
        assert "write_ledger_entry" in formatted
        assert "ledger.py" in formatted
        assert "controller.py" in formatted

        # 2. Direct graph:<symbol> ego-network query retrieves seed + 1-hop callee + 1-hop caller
        ego_res = pipeline.search("graph:execute_billing_cycle", codebase_dir=root, top_k=6)
        ego_files = {r.file_path for r in ego_res}
        assert "billing.py" in ego_files
        assert "ledger.py" in ego_files
        assert "controller.py" in ego_files

        # 3. Simulate a legacy cached chunks.json (strip 'calls' and 'imports' on disk) and verify load_index auto-backfills in RAM
        storage_dir = pipeline._resolve_storage_dir(root)
        chunks_file = storage_dir / "chunks.json"
        raw_data = json.loads(chunks_file.read_bytes().decode("utf-8"))
        for item in raw_data:
            item.pop("calls", None)
            item.pop("imports", None)
        chunks_file.write_text(json.dumps(raw_data), encoding="utf-8")

        legacy_pipeline = CodebaseRAGPipeline()
        assert legacy_pipeline.load_index(root) is True
        # Verify calls & call_to_indices were automatically backfilled in memory without re-indexing!
        assert "write_ledger_entry" in legacy_pipeline._vector_store.call_to_indices
        assert "execute_billing_cycle" in legacy_pipeline._vector_store.call_to_indices


def test_cross_file_n_plus_one_and_branch_inspector():
    """Unit test: Cross-file transitive N+1 detection, missing else, bare/swallowed except, and caller contracts."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "db_repo.py").write_text(
            """def fetch_customer_orders(user_id: str, db) -> list:
    \"\"\"Executes database query for customer orders.\"\"\"
    return db.execute(f"SELECT * FROM orders WHERE user_id = '{user_id}'")
""",
            encoding="utf-8",
        )
        (root / "service.py").write_text(
            """from db_repo import fetch_customer_orders

def sync_active_users(users: list, db) -> list:
    \"\"\"Synchronizes active users with potential N+1, missing else, and swallowed exception.\"\"\"
    synced = []
    for u in users:
        orders = fetch_customer_orders(u["id"], db)
        if u.get("vip"):
            synced.append((u["id"], len(orders)))
    try:
        db.commit()
    except:
        pass
    return synced
""",
            encoding="utf-8",
        )
        (root / "api_router.py").write_text(
            """from service import sync_active_users

def trigger_user_sync_endpoint(payload: dict, db):
    \"\"\"Unprotected caller without try/except.\"\"\"
    return sync_active_users(payload["users"], db)

def safe_scheduled_sync(payload: dict, db):
    \"\"\"Protected caller inside try/except.\"\"\"
    try:
        return sync_active_users(payload["users"], db)
    except RuntimeError as exc:
        return {"error": str(exc)}
""",
            encoding="utf-8",
        )

        pipeline = CodebaseRAGPipeline()
        pipeline.index_codebase(root)

        # 1. Run deterministic inspect_branches on sync_active_users
        report = pipeline.inspect_branches("sync_active_users", file_path="service.py", codebase_dir=root)
        assert len(report) < 5500
        assert "AST Edge-Case & Risk Report: `sync_active_users`" in report
        assert "fetch_customer_orders -> db.execute" in report
        assert "potential N+1" in report
        assert "has no else/fallthrough guard" in report
        assert "bare 'except:'" in report
        assert "swallowed exception" in report
        assert "**Upstream Callers (2 total)**: 1 without try/except" in report
        assert "api_router.py:L5" in report
        assert "Next Graph Hops (RAM Tree Pointers for Hardening)" in report
        assert "chunk:db_repo.py:0" in report

        # 2. Verify Turn-1 Hybrid Search automatically embeds compact [RISKS: ...] banner on top chunks
        search_out = codebase_rag_search(
            query="sync_active_users",
            codebase_path=str(root),
            search_mode="hybrid",
            top_k=3,
        )
        assert len(search_out) < 5500
        assert "[RISKS:" in search_out
        assert "N+1 loop I/O:" in search_out
        assert "Missing else/guard:" in search_out
        assert "caller(s) without try/except:" in search_out

        # 3. Verify MCP tool codebase_rag_inspect_branches end-to-end
        mcp_inspect = codebase_rag_inspect_branches(
            symbol_name="sync_active_users",
            file_path="service.py",
            codebase_path=str(root),
        )
        assert "AST Edge-Case & Risk Report: `sync_active_users`" in mcp_inspect
        assert "fetch_customer_orders -> db.execute" in mcp_inspect


import unittest
from tests.test_rag import (
    test_agent_harness_features,
    test_multiple_codebase_isolation,
    test_rag_pipeline_progressive_indexing,
)


class TestLatestResearchAndIntegrationSuite(unittest.TestCase):
    def test_01_multilang_ast_chunking_and_contextual_headers(self):
        test_multilang_ast_chunking_and_contextual_headers()

    def test_02_prefiltered_search_guarantees_scoped_results(self):
        test_prefiltered_search_guarantees_scoped_results()

    def test_03_query_expansion_and_late_interaction_reranker(self):
        test_query_expansion_and_late_interaction_reranker()

    def test_04_o1_symbol_lookup_and_comment_filtering(self):
        test_o1_symbol_lookup_and_comment_filtering()

    def test_05_pagerank_dependency_graph_repo_map(self):
        test_pagerank_dependency_graph_repo_map()

    def test_06_batch_search_and_compact_formatting(self):
        test_batch_search_and_compact_formatting()

    def test_07_xxhash_orjson_persistence_and_sync_cooldown(self):
        test_xxhash_orjson_persistence_and_sync_cooldown()

    def test_08_integration_progressive_indexing(self):
        test_rag_pipeline_progressive_indexing()

    def test_09_integration_multiple_codebase_isolation(self):
        test_multiple_codebase_isolation()

    def test_10_integration_agent_harness_features(self):
        test_agent_harness_features()

    def test_11_strict_inline_char_budget_and_cursor_navigation(self):
        test_strict_inline_char_budget_and_cursor_navigation()

    def test_12_graph_hop_navigation_and_legacy_backfill(self):
        test_graph_hop_navigation_and_legacy_backfill()

    def test_13_cross_file_n_plus_one_and_branch_inspector(self):
        test_cross_file_n_plus_one_and_branch_inspector()


if __name__ == "__main__":
    unittest.main()

