import os
import shutil
import tempfile
import time
from pathlib import Path

from antigravity_rag.config import RAGConfig
from antigravity_rag.pipeline import CodebaseRAGPipeline
from antigravity_rag.chunker import SmartCodeChunker
from antigravity_rag.progressive_tracker import ProgressiveTracker


def test_rag_pipeline_progressive_indexing():
    # Setup temporary directory as mock codebase
    with tempfile.TemporaryDirectory() as temp_dir:
        codebase = Path(temp_dir)

        # 1. Create initial files
        file1 = codebase / "auth_service.py"
        file1.write_text(
            """
class AuthService:
    def __init__(self, secret_key: str):
        self.secret_key = secret_key

    def verify_token(self, token: str) -> bool:
        \"\"\"Validates JWT token against secret key.\"\"\"
        return token.startswith("Bearer ") and len(token) > 10
""",
            encoding="utf-8",
        )

        file2 = codebase / "database.py"
        file2.write_text(
            """
class DatabaseConnection:
    def __init__(self, uri: str):
        self.uri = uri

    def execute_query(self, sql: str):
        print(f"Executing: {sql}")
""",
            encoding="utf-8",
        )

        config = RAGConfig(
            index_dir_name=".rag_test_idx",
            chunk_size_lines=30,
            chunk_overlap_lines=5,
        )
        pipeline = CodebaseRAGPipeline(config)

        # Initial indexing
        summary1 = pipeline.index_codebase(codebase)
        print("Summary 1:", summary1.format_text())
        assert summary1.added_files == 2
        assert summary1.total_chunks >= 2
        assert not summary1.is_up_to_date

        # Immediate re-indexing (No changes made) -> should be up to date
        summary2 = pipeline.index_codebase(codebase)
        print("Summary 2:", summary2.format_text())
        assert summary2.is_up_to_date
        assert summary2.added_files == 0
        assert summary2.modified_files == 0
        assert summary2.unchanged_files == 2

        # 2. Modify one file (Progressive update)
        time.sleep(0.05)
        file1.write_text(
            """
class AuthService:
    def __init__(self, secret_key: str, salt: str):
        self.secret_key = secret_key
        self.salt = salt

    def verify_token(self, token: str) -> bool:
        \"\"\"Validates JWT token with salt.\"\"\"
        return token.startswith("Bearer_v2 ")

    def refresh_session(self, user_id: str) -> str:
        return f"token_for_{user_id}"
""",
            encoding="utf-8",
        )

        summary3 = pipeline.index_codebase(codebase)
        print("Summary 3:", summary3.format_text())
        assert summary3.modified_files == 1
        assert summary3.unchanged_files == 1
        assert summary3.added_files == 0

        # 3. Test Hybrid Search
        results = pipeline.search("verify JWT token and salt", codebase_dir=codebase, top_k=2)
        assert len(results) > 0
        assert results[0].file_path == "auth_service.py"
        assert "verify_token" in results[0].symbols or "AuthService" in results[0].symbols

        # Symbol search for execute_query
        sym_results = pipeline.search("execute_query", codebase_dir=codebase, mode="symbol", top_k=2)
        assert len(sym_results) > 0
        assert sym_results[0].file_path == "database.py"

        # 4. Delete one file
        file2.unlink()
        summary4 = pipeline.index_codebase(codebase)
        print("Summary 4:", summary4.format_text())
        assert summary4.deleted_files == 1
        assert summary4.unchanged_files == 1

        print("Progressive indexing tests passed successfully!")


def test_multiple_codebase_isolation():
    """Verifies that indexing and searching multiple different codebases never mixes their data."""
    with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
        codebase_a = Path(dir_a)
        codebase_b = Path(dir_b)

        # Codebase A has a unique billing feature
        (codebase_a / "billing.py").write_text(
            """
def process_stripe_payment(amount: float, customer_id: str):
    print("Charging Stripe customer:", customer_id)
""",
            encoding="utf-8",
        )

        # Codebase B has a unique robotics feature
        (codebase_b / "robotics.py").write_text(
            """
def control_robotic_arm(joint_angles: list[float]):
    print("Actuating robotic servos with angles:", joint_angles)
""",
            encoding="utf-8",
        )

        pipeline = CodebaseRAGPipeline()

        # 1. Index Codebase A
        summary_a = pipeline.index_codebase(codebase_a)
        assert summary_a.added_files == 1

        # Search in Codebase A: should find billing, and CANNOT contain any file from Codebase B
        res_a_billing = pipeline.search("process_stripe_payment", codebase_dir=codebase_a)
        assert len(res_a_billing) > 0
        assert all(r.file_path == "billing.py" for r in res_a_billing)
        assert not any("robotics.py" in r.file_path for r in res_a_billing)

        # Symbol search in Codebase A for Codebase B's symbol must be strictly empty
        res_a_sym = pipeline.search("control_robotic_arm", codebase_dir=codebase_a, mode="symbol")
        assert len(res_a_sym) == 0

        # 2. Switch to Codebase B and index it
        summary_b = pipeline.index_codebase(codebase_b)
        assert summary_b.added_files == 1

        # Search in Codebase B: should find robotics, and CANNOT contain any file from Codebase A
        res_b_robotics = pipeline.search("control_robotic_arm", codebase_dir=codebase_b)
        assert len(res_b_robotics) > 0
        assert all(r.file_path == "robotics.py" for r in res_b_robotics)
        assert not any("billing.py" in r.file_path for r in res_b_robotics)

        # Symbol search in Codebase B for Codebase A's symbol must be strictly empty
        res_b_sym = pipeline.search("process_stripe_payment", codebase_dir=codebase_b, mode="symbol")
        assert len(res_b_sym) == 0

        # 3. Switch back to Codebase A: verify zero cross-contamination
        res_a_again = pipeline.search("process_stripe_payment", codebase_dir=codebase_a)
        assert len(res_a_again) > 0
        assert all(r.file_path == "billing.py" for r in res_a_again)
        assert not any("robotics.py" in r.file_path for r in res_a_again)

        res_a_sym_again = pipeline.search("control_robotic_arm", codebase_dir=codebase_a, mode="symbol")
        assert len(res_a_sym_again) == 0

        print("Multi-codebase isolation test PASSED: 100% isolated, zero mixing!")


def test_agent_harness_features():
    """Validates all 6 Tech-Lead upgrades: AST chunking, line-numbered snippets, auto-sync on search, filters, repo_map, and symbol_lookup."""
    with tempfile.TemporaryDirectory() as temp_dir:
        codebase = Path(temp_dir)

        # Ensure .egg-info directories are strictly ignored
        egg_dir = codebase / "dummy.egg-info"
        egg_dir.mkdir()
        (egg_dir / "SOURCES.txt").write_text("should_be_ignored.py\n", encoding="utf-8")

        src_dir = codebase / "services"
        src_dir.mkdir()
        (src_dir / "payment.py").write_text(
            """\"\"\"Payment processing service.\"\"\"

class PaymentProcessor:
    \"\"\"Handles credit card and wallet transactions.\"\"\"

    def __init__(self, merchant_id: str):
        self.merchant_id = merchant_id

    def charge_card(self, amount: float, currency: str = "USD") -> dict:
        \"\"\"Charges a customer card and returns receipt.\"\"\"
        if amount <= 0:
            raise ValueError("Amount must be positive")
        return {"merchant": self.merchant_id, "amount": amount, "currency": currency}
""",
            encoding="utf-8",
        )

        (codebase / "main.py").write_text(
            """from services.payment import PaymentProcessor

def checkout_order(order_total: float):
    processor = PaymentProcessor("merch_99")
    return processor.charge_card(order_total, "LKR")
""",
            encoding="utf-8",
        )

        pipeline = CodebaseRAGPipeline()

        # 1. Test Auto-Sync on Search (even before explicit index_codebase!)
        results = pipeline.search("charge_card", codebase_dir=codebase, mode="hybrid")
        assert len(results) > 0
        assert results[0].file_path == "services/payment.py"
        assert "PaymentProcessor" in results[0].symbols
        assert "charge_card" in results[0].symbols
        assert "class PaymentProcessor" in results[0].scope

        # Verify .egg-info was completely ignored
        status = pipeline.get_status(codebase)
        assert status["total_files"] == 2

        # 2. Verify 1-indexed line-numbered output in markdown formatting
        md_out = results[0].format_markdown(str(codebase))
        assert ": class PaymentProcessor:" in md_out
        assert ":     def charge_card(" in md_out
        assert "Scope: `class PaymentProcessor`" in md_out

        # 3. Verify file_pattern filtering
        filtered_main = pipeline.search("PaymentProcessor", codebase_dir=codebase, file_pattern="main.py")
        assert len(filtered_main) == 1
        assert filtered_main[0].file_path == "main.py"

        filtered_services = pipeline.search("PaymentProcessor", codebase_dir=codebase, file_pattern="services/*")
        assert len(filtered_services) == 1
        assert filtered_services[0].file_path == "services/payment.py"

        # 4. Verify Auto-Sync when a file is modified right before search()
        time.sleep(0.05)
        (codebase / "main.py").write_text(
            """from services.payment import PaymentProcessor

def checkout_order(order_total: float):
    processor = PaymentProcessor("merch_99")
    return processor.charge_card(order_total, "LKR")

def refund_order(tx_id: str) -> bool:
    \"\"\"Processes a full customer refund by transaction ID.\"\"\"
    return tx_id.startswith("tx_")
""",
            encoding="utf-8",
        )
        # Call search directly WITHOUT calling index_codebase -> auto_sync should detect & index refund_order!
        refund_res = pipeline.search("refund_order", codebase_dir=codebase)
        assert len(refund_res) > 0
        assert refund_res[0].file_path == "main.py"
        assert "refund_order" in refund_res[0].symbols

        # 5. Verify Repository Structural Map (get_repo_map)
        repo_map = pipeline.get_repo_map(codebase_dir=codebase)
        assert "PaymentProcessor" in repo_map
        assert "charge_card" in repo_map
        assert "checkout_order" in repo_map
        assert "refund_order" in repo_map

        # 6. Verify Exact Symbol Lookup & Call-Site Tracing (lookup_symbol)
        sym_lookup = pipeline.lookup_symbol("charge_card", codebase_dir=codebase, include_usages=True)
        assert "### Symbol Lookup: `charge_card`" in sym_lookup
        assert "Definitions (" in sym_lookup
        assert "services/payment.py" in sym_lookup
        assert "References & Call Sites" in sym_lookup
        assert "main.py:5" in sym_lookup

        # 7. Verify Smart Noise Filtering (migrations, boilerplate, lockfiles, tiny __init__.py ignored)
        mig_dir = src_dir / "migrations"
        mig_dir.mkdir(exist_ok=True)
        (mig_dir / "0001_initial.py").write_text("class Migration:\n    pass\n", encoding="utf-8")
        (src_dir / "__init__.py").write_text("# pkg\n", encoding="utf-8")  # < 64 bytes -> skipped
        (codebase / "wsgi.py").write_text("application = None\n", encoding="utf-8")
        (codebase / "manage.py").write_text("import sys\n", encoding="utf-8")
        (codebase / "package-lock.json").write_text('{"lockfileVersion": 3}\n', encoding="utf-8")

        # Verify prioritize_files puts query-matching implementation files ahead of tests
        candidates = ["tests/test_payment.py", "config.json", "services/payment.py", "services/invoice.py"]
        ordered = ProgressiveTracker.prioritize_files(candidates, focus_query="invoice approval")
        assert ordered[0] == "services/invoice.py"
        assert ordered[-1] == "tests/test_payment.py"

        # 8. Verify reset_index and zero in-repo file pollution
        # Create a simulated legacy .antigravity_rag folder and verify it gets cleaned up automatically
        legacy_dir = codebase / ".antigravity_rag"
        legacy_dir.mkdir(exist_ok=True)
        (legacy_dir / "chunks.json").write_text("[]", encoding="utf-8")

        reset_summary = pipeline.reset_index(codebase)
        assert reset_summary.total_files_indexed == 2
        assert reset_summary.added_files == 2
        assert not (codebase / ".antigravity_rag").exists(), "No .antigravity_rag folder should exist inside the codebase!"

        print("All 6 Agent Harness upgrades + Smart Focused Indexing + Zero In-Repo File Pollution validated successfully!")


if __name__ == "__main__":
    test_rag_pipeline_progressive_indexing()
    test_multiple_codebase_isolation()
    test_agent_harness_features()



