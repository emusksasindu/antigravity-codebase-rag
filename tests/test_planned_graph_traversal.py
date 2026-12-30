import tempfile
from pathlib import Path

from antigravity_rag.config import RAGConfig
from antigravity_rag.pipeline import CodebaseRAGPipeline


def _make_pipeline(tmp_dir: Path) -> CodebaseRAGPipeline:
    cfg = RAGConfig(
        storage_dir=str(tmp_dir / ".rag_cache"),
        auto_sync_cooldown_sec=0.0,
    )
    return CodebaseRAGPipeline(config=cfg)


def test_intent_pruned_single_hop_hub_node():
    """Hub node with many callers should rank intent-matched callers first and respect @dir."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()

        (repo / "audit.py").write_text(
            "def persist_record(payload):\n"
            "    return payload\n\n"
            "def record_audit_event(kind, payload):\n"
            "    return persist_record({'kind': kind, 'payload': payload})\n",
            encoding="utf-8",
        )
        (repo / "shipping.py").write_text(
            "from audit import record_audit_event\n"
            "def generate_shipping_label(pkg):\n"
            "    return record_audit_event('shipping', pkg)\n",
            encoding="utf-8",
        )
        (repo / "digest.py").write_text(
            "from audit import record_audit_event\n"
            "def send_email_digest(user_id):\n"
            "    return record_audit_event('email', user_id)\n",
            encoding="utf-8",
        )
        (repo / "billing.py").write_text(
            "from audit import record_audit_event\n"
            "def process_billing_refund(invoice_id):\n"
            "    return record_audit_event('billing_refund', invoice_id)\n",
            encoding="utf-8",
        )

        pipeline = _make_pipeline(root)
        pipeline.index_codebase(repo, force_full=True)

        # Intent-pruned callers only
        res_callers = pipeline.search(
            "graph:record_audit_event @intent=billing refund @dir=callers",
            codebase_dir=repo,
            top_k=4,
            auto_sync=False,
        )
        hop_files = [r.file_path for r in res_callers if r.search_type.startswith("graph_hop:")]
        assert hop_files, "Expected at least one caller hop"
        assert hop_files[0] == "billing.py", f"Expected billing.py first, got {hop_files}"
        assert "audit.py" not in hop_files, "Outgoing callee persist_record should be excluded by @dir=callers"

        # Outgoing calls only
        res_calls = pipeline.search(
            "graph:record_audit_event @dir=calls",
            codebase_dir=repo,
            top_k=4,
            auto_sync=False,
        )
        out_syms = [s for r in res_calls if r.search_type.startswith("graph_hop:") for s in r.symbols]
        assert "persist_record" in out_syms
        assert "process_billing_refund" not in out_syms

        # Edge cases: empty seeds, max_neighbors=0, invalid direction
        assert pipeline._vector_store.get_graph_neighbors([], max_neighbors=5) == ([], [])
        assert pipeline._vector_store.get_graph_neighbors(pipeline._vector_store.chunks[:1], max_neighbors=0) == ([], [])


def test_path_confirmation_confirmed_vs_top_up_and_bridge_injection():
    """Connected 2-hop chain should mark endpoints confirmed, inject middle bridge, and demote distractors."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()

        (repo / "signup_controller.py").write_text(
            "from token_bridge import issue_session_bridge\n\n"
            "def handle_signup(user_email):\n"
            "    return issue_session_bridge(user_email)\n",
            encoding="utf-8",
        )
        (repo / "token_bridge.py").write_text(
            "from billing_webhook import dispatch_billing_webhook\n\n"
            "def issue_session_bridge(user_email):\n"
            "    token = f'tok_{user_email}'\n"
            "    return dispatch_billing_webhook(token)\n",
            encoding="utf-8",
        )
        (repo / "billing_webhook.py").write_text(
            "def dispatch_billing_webhook(token):\n"
            "    return {'sent': True, 'token': token}\n",
            encoding="utf-8",
        )
        (repo / "distractor_notes.py").write_text(
            "def unrelated_signup_billing_doc():\n"
            "    # handle_signup dispatch_billing_webhook mock placeholder\n"
            "    return 'handle_signup dispatch_billing_webhook'\n",
            encoding="utf-8",
        )

        pipeline = _make_pipeline(root)
        pipeline.index_codebase(repo, force_full=True)

        results = pipeline.search(
            "handle_signup dispatch_billing_webhook",
            codebase_dir=repo,
            top_k=6,
            mode="hybrid",
            auto_sync=False,
        )
        tiers_by_file = {r.file_path: r.path_tier for r in results}
        assert tiers_by_file.get("signup_controller.py") == "confirmed"
        assert tiers_by_file.get("billing_webhook.py") == "confirmed"
        assert tiers_by_file.get("token_bridge.py") in ("confirmed", "bridge")
        if "distractor_notes.py" in tiers_by_file:
            assert tiers_by_file["distractor_notes.py"] == "top_up"

        # Explicitly verify 2-hop middle bridge discovery when middle hop is absent from seeds
        signup_c = next(c for c in pipeline._vector_store.chunks if c.file_path == "signup_controller.py")
        billing_c = next(c for c in pipeline._vector_store.chunks if c.file_path == "billing_webhook.py")
        confirmed_map, bridges = pipeline._vector_store.find_confirmed_call_paths(
            [signup_c, billing_c], max_hops=2, max_bridges=2
        )
        assert signup_c.chunk_id in confirmed_map
        assert billing_c.chunk_id in confirmed_map
        assert any(bc.file_path == "token_bridge.py" for _, bc in bridges)

        formatted = pipeline.format_search_results(results, query="handle_signup dispatch_billing_webhook")
        assert "[CONFIRMED PATH]" in formatted
        assert len(formatted) < 5500


def test_parse_dont_execute_planned_traversal_and_soft_fallback():
    """plan: queries should resolve exact chains AND soft-resolve slightly mismatched symbol names."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()

        (repo / "auth_service.py").write_text(
            "from token_validator import verify_jwt_token\n\n"
            "def authenticate_request(header):\n"
            "    return verify_jwt_token(header)\n",
            encoding="utf-8",
        )
        (repo / "token_validator.py").write_text(
            "from user_repo import fetch_user_profile\n\n"
            "def verify_jwt_token(header):\n"
            "    return fetch_user_profile(header)\n",
            encoding="utf-8",
        )
        (repo / "user_repo.py").write_text(
            "def fetch_user_profile(uid):\n"
            "    return {'id': uid}\n",
            encoding="utf-8",
        )

        pipeline = _make_pipeline(root)
        pipeline.index_codebase(repo, force_full=True)

        # Exact planned traversal
        exact_plan = pipeline.search(
            "plan:authenticate_request -> verify_jwt_token -> fetch_user_profile",
            codebase_dir=repo,
            top_k=6,
            auto_sync=False,
        )
        exact_files = [r.file_path for r in exact_plan]
        assert exact_files[:3] == ["auth_service.py", "token_validator.py", "user_repo.py"]
        assert all(r.path_tier in ("confirmed", "bridge") for r in exact_plan)

        # Parse-Don't-Execute resilience: slightly wrong / partial symbol names still resolve!
        fuzzy_plan = pipeline.search(
            "plan:AuthService -> verifyToken -> UserRepo",
            codebase_dir=repo,
            top_k=6,
            auto_sync=False,
        )
        fuzzy_files = {r.file_path for r in fuzzy_plan}
        assert "auth_service.py" in fuzzy_files
        assert "token_validator.py" in fuzzy_files
        assert "user_repo.py" in fuzzy_files

        # Edge cases: empty plan & unknown symbols never crash
        assert pipeline.search("plan:   ", codebase_dir=repo, top_k=4, auto_sync=False) == []
        unknown = pipeline.search("plan:TotallyFakeAlpha -> TotallyFakeBeta", codebase_dir=repo, top_k=4, auto_sync=False)
        assert isinstance(unknown, list)


def test_interleaved_bridge_reseeding_across_invisible_edges():
    """Cross-boundary event keys / API routes should bridge files with no direct AST call edge."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()

        (repo / "order_producer.py").write_text(
            "def publish_order_settlement(bus, order_id):\n"
            "    topic = 'order.payment_settled'\n"
            "    return bus.emit(topic, {'order_id': order_id})\n",
            encoding="utf-8",
        )
        (repo / "settlement_consumer.py").write_text(
            "def on_settlement_received(event_bus):\n"
            "    event_bus.subscribe('order.payment_settled', handle_ledger)\n"
            "    return True\n",
            encoding="utf-8",
        )
        (repo / "other_worker.py").write_text(
            "def publish_order_metrics(stats):\n"
            "    return stats.increment('metrics.count')\n",
            encoding="utf-8",
        )

        pipeline = _make_pipeline(root)
        pipeline.index_codebase(repo, force_full=True)

        results = pipeline.search(
            "publish_order_settlement",
            codebase_dir=repo,
            top_k=6,
            mode="hybrid",
            auto_sync=False,
        )
        files = {r.file_path: r for r in results}
        assert "order_producer.py" in files
        assert "settlement_consumer.py" in files, f"Expected bridge re-seeding to find consumer, got {list(files)}"
        assert files["settlement_consumer.py"].path_tier == "bridge"
        assert "order.payment_settled" in files["settlement_consumer.py"].path_reason


def test_risk_banners_and_branch_inspector_preserved_with_confirmed_paths():
    """Upgrades must preserve [RISKS: ...] inline banners and inspect_branches accuracy."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()

        (repo / "order_sync.py").write_text(
            "from db_layer import query_order_row\n\n"
            "def sync_all_orders(order_ids):\n"
            "    results = []\n"
            "    for oid in order_ids:\n"
            "        try:\n"
            "            results.append(query_order_row(oid))\n"
            "        except:\n"
            "            pass\n"
            "    return results\n",
            encoding="utf-8",
        )
        (repo / "db_layer.py").write_text(
            "def query_order_row(oid):\n"
            "    return db.execute('SELECT * FROM orders WHERE id = ?', (oid,))\n",
            encoding="utf-8",
        )

        pipeline = _make_pipeline(root)
        pipeline.index_codebase(repo, force_full=True)

        results = pipeline.search(
            "sync_all_orders query_order_row",
            codebase_dir=repo,
            top_k=6,
            mode="hybrid",
            auto_sync=False,
        )
        formatted = pipeline.format_search_results(results, query="sync_all_orders query_order_row")
        assert "[CONFIRMED PATH]" in formatted
        assert "[RISKS:" in formatted, f"Expected [RISKS: ...] banner to be preserved! Got:\n{formatted}"

        branch_report = pipeline.inspect_branches("sync_all_orders", file_path="order_sync.py", codebase_dir=repo)
        assert "N+1" in branch_report or "loop" in branch_report.lower()
        assert "except" in branch_report.lower()
