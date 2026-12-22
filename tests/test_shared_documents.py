import io
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from core.documents import extract_documents, document_context, MAX_CHARACTERS
from core.protocols.agent_zero_loop import run_agent_zero_experiment
from core.agent_zero import AgentZero
from core.exports.html_export import run_to_html


class SharedDocumentsTests(unittest.TestCase):
    def test_zip_filters_and_preserves_paths(self):
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("core/example.py", "print('reference only')")
            archive.writestr(".env", "SECRET")
            archive.writestr("../outside.md", "excluded")
            archive.writestr(".venv/example.py", "excluded")
            archive.writestr("nested.zip", "excluded")
        records, notices = extract_documents("source.zip", stream.getvalue())
        self.assertEqual([r["name"] for r in records], ["source.zip/core/example.py"])
        self.assertEqual(len(notices), 4)
        self.assertEqual(len(records[0]["sha256"]), 64)

    def test_invalid_and_oversized_input(self):
        for name, data in [("bad.txt", b"\xff"), ("empty.md", b""), ("broken.zip", b"bad")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                extract_documents(name, data)
        with self.assertRaises(ValueError):
            document_context([{"name": "big.md", "text": "x" * MAX_CHARACTERS}])
        self.assertEqual(document_context([]), "")

    def test_pdf_text_and_page_references(self):
        from reportlab.pdfgen.canvas import Canvas
        stream = io.BytesIO()
        canvas = Canvas(stream)
        canvas.drawString(72, 720, "Document evidence sentinel")
        canvas.showPage()
        canvas.save()
        records, notices = extract_documents("paper.pdf", stream.getvalue())
        self.assertIn("[Page 1]", records[0]["text"])
        self.assertIn("Document evidence sentinel", records[0]["text"])
        self.assertEqual(notices, [])
        with self.assertRaises(ValueError):
            extract_documents("invalid.pdf", b"not a PDF")

    def test_sources_reach_all_run_stages_and_exports(self):
        from core.protocols import agent_zero_loop as loop
        source = "Unique source sentinel <script>alert(1)</script>"
        documents, _ = extract_documents("brief.md", source.encode())
        cfg = {"task": {"description": "Test topic"}, "shared_documents": documents,
               "agent_zero": {"max_rounds": 1}}
        captured = {}
        initialize, decide, final = AgentZero.initialize, AgentZero.decide, AgentZero.write_final_brief
        review = loop.run_peer_review_for_agent
        def init_wrapper(self, *args, **kwargs):
            captured["initialization"] = kwargs["shared_evidence"]
            return initialize(self, *args, **kwargs)
        def decide_wrapper(self, context, roster):
            captured["decision"] = context
            return decide(self, context, roster)
        def final_wrapper(self, context, fallback):
            captured["final"] = context
            return final(self, context, fallback)
        def review_wrapper(*args, **kwargs):
            captured.setdefault("reviews", []).append(args[5])
            return review(*args, **kwargs)
        with patch.object(AgentZero, "initialize", init_wrapper), patch.object(AgentZero, "decide", decide_wrapper), \
             patch.object(AgentZero, "write_final_brief", final_wrapper), \
             patch.object(loop, "run_peer_review_for_agent", review_wrapper):
            result = run_agent_zero_experiment(cfg, dry_run=True)
        for phase in ("initialization", "decision", "final"):
            self.assertIn(source, captured[phase], phase)
        self.assertTrue(captured["reviews"])
        for context in captured["reviews"]:
            self.assertIn(source, context)
        # Capture actual contribution prompts, including agents instantiated later.
        from core.agent import Agent
        from core.hub import CommunicationHub
        agent = Agent({"name": "Later agent", "provider": "OpenAI", "model": "gpt-4o"}, cfg)
        hub = CommunicationHub("item", {"topic": "test"}, "Blind", [agent.name])
        agent.call(hub.build_context(agent.name, 0), dry_run=True)
        self.assertIn(source, agent._last_user_message)
        self.assertEqual(result["shared_documents"], documents)
        html = run_to_html(result, cfg)
        self.assertIn("brief.md", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>alert(1)</script>", html)


if __name__ == "__main__":
    unittest.main()
