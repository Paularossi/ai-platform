"""Offline checks for the bounded production launch and failure handling."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from experiments.acl.runner import acl_batch, execution


class ExecutionTests(unittest.TestCase):
    def test_connection_retry_limit(self):
        error = httpx.RemoteProtocolError("truncated")
        with (patch.object(execution, "invoke", side_effect=[error, error, "ok"]) as call,
              patch.object(execution.time, "sleep") as pause, redirect_stdout(io.StringIO())):
            self.assertEqual(execution.invoke_with_retry(None, "complete", "A", "review"), "ok")
            self.assertEqual(call.call_count, 3)
            self.assertEqual([c.args[0] for c in pause.call_args_list], [5, 15])
            call.side_effect = error
            with self.assertRaises(httpx.RemoteProtocolError):
                execution.invoke_with_retry(None, "complete", "B", "review")
            self.assertEqual(call.call_count, 7)

    def test_permanent_failure(self):
        for code in (400, 401, 402, 403, 429):
            exc = RuntimeError()
            exc.status_code = code
            self.assertFalse(execution.is_transient(exc))
        self.assertFalse(execution.is_transient(ValueError("unverified quote")))
        server_error = RuntimeError()
        server_error.code = 503
        self.assertTrue(execution.is_transient(server_error))

    def test_one_block_preview(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as preview:
            acl_batch.run_both_orders("production", block=1, output=Path(tmp))
            jobs = [line for line in preview.getvalue().splitlines() if line.startswith("production-")]
            self.assertEqual(len(jobs), 9)
            self.assertTrue(all(x.startswith("production-B01-") for x in jobs))
            self.assertEqual(list(Path(tmp).iterdir()), [])
