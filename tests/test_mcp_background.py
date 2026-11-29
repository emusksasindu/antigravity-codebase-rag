"""Tests for background threaded indexing and immediate status in antigravity_rag.mcp_server."""

from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path

from antigravity_rag import mcp_server


class TestMCPBackgroundIndexing(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="rag_bg_test_"))
        (self.tmp_dir / "doc1.md").write_text("# Contract A\nMonthly maintenance fee is $2500.\n", encoding="utf-8")
        (self.tmp_dir / "doc2.md").write_text("# Invoice B\nElevator repair ticket #3802624.\n", encoding="utf-8")

    def tearDown(self) -> None:
        # Clean up index storage created for this temp dir
        try:
            mcp_server.pipeline.reset_index(self.tmp_dir)
            storage_dir = mcp_server.pipeline._resolve_storage_dir(self.tmp_dir)
            if storage_dir.exists():
                shutil.rmtree(storage_dir, ignore_errors=True)
        except Exception:
            pass
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_background_index_returns_immediately_and_completes(self) -> None:
        t0 = time.perf_counter()
        resp = mcp_server.codebase_rag_index(
            codebase_path=str(self.tmp_dir),
            file_pattern="*.md",
            max_files=0,
            background=True,
        )
        call_elapsed = time.perf_counter() - t0

        self.assertLess(call_elapsed, 1.0, f"Background index took too long to return: {call_elapsed:.2f}s")
        self.assertIn("[BACKGROUND INDEXING STARTED]", resp)
        self.assertIn("Status: running", resp)

        # Poll status until background thread completes
        deadline = time.time() + 30.0
        status_text = ""
        while time.time() < deadline:
            status_text = mcp_server.codebase_rag_status(codebase_path=str(self.tmp_dir))
            if "Background Job: [COMPLETED]" in status_text:
                break
            self.assertNotIn("Background Job: [FAILED]", status_text)
            time.sleep(0.25)

        self.assertIn("Background Job: [COMPLETED]", status_text)
        self.assertIn("Indexed Files in DB: 2", status_text)
        self.assertIn("[IN SYNC]", status_text)

        # Verify search works after background indexing
        search_out = mcp_server.codebase_rag_search(
            query="monthly maintenance fee",
            codebase_path=str(self.tmp_dir),
            top_k=2,
        )
        self.assertIn("doc1.md", search_out)

    def test_background_sync_after_modification(self) -> None:
        # Initial sync
        mcp_server.codebase_rag_index(
            codebase_path=str(self.tmp_dir),
            background=False,
        )
        # Modify doc2.md
        (self.tmp_dir / "doc2.md").write_text("# Invoice B\nUpdated emergency hoistway repair.\n", encoding="utf-8")

        t0 = time.perf_counter()
        sync_resp = mcp_server.codebase_rag_sync(
            codebase_path=str(self.tmp_dir),
            background=True,
        )
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertIn("[BACKGROUND INDEXING STARTED]", sync_resp)

        deadline = time.time() + 30.0
        status_text = ""
        while time.time() < deadline:
            status_text = mcp_server.codebase_rag_status(codebase_path=str(self.tmp_dir))
            if "Background Job: [COMPLETED]" in status_text:
                break
            time.sleep(0.25)

        self.assertIn("Background Job: [COMPLETED]", status_text)
        self.assertIn("[IN SYNC]", status_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
