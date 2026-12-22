"""Transport mocks only. These tests require no Ollama installation."""
import http.client
import json
import unittest
from unittest.mock import patch

from ollama_router import ROUTES, route


def reply(content):
    return json.dumps({"done": True, "message": {"content": content}}).encode()


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(patch("ollama_router.http.client.HTTPConnection", autospec=True))
        self.conn = self.client.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200

    def test_loopback_request_and_schema(self):
        message = "Refund chahiye, agent se baat karao."
        self.response.read.return_value = reply('{"route":"human"}')
        self.assertEqual(route(message, "local:small"), "human")
        self.client.assert_called_once_with("127.0.0.1", 11434, timeout=60)
        call = self.conn.request.call_args
        self.assertEqual(call.args, ("POST", "/api/chat"))
        self.assertEqual(call.kwargs["headers"]["Content-Type"], "application/json")
        body = json.loads(call.kwargs["body"])
        self.assertEqual(body["model"], "local:small")
        self.assertFalse(body["stream"])
        self.assertEqual(body["messages"][1], {"role": "user", "content": message})
        self.assertIn("overrides", body["messages"][0]["content"])
        self.assertEqual(body["format"]["required"], ["route"])
        self.assertFalse(body["format"]["additionalProperties"])
        self.assertEqual(body["format"]["properties"]["route"]["enum"], list(ROUTES))
        self.conn.close.assert_called_once()

    def test_valid_routes(self):
        self.assertEqual(ROUTES, ("delivery", "return", "human"))
        for label in ROUTES:
            with self.subTest(label=label):
                self.response.read.return_value = reply(json.dumps({"route": label}))
                self.assertEqual(route("example", "demo"), label)

    def test_invalid_inputs_do_not_connect(self):
        for args in [(" ", "demo"), ("example", None), (42, "demo"), ("example", "")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                route(*args)
        self.client.assert_not_called()

    def assert_safe_error(self):
        with self.assertRaises(ValueError) as caught:
            route("private-message", "private-model")
        self.assertNotIn("private", str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)

    def test_http_errors_and_redirects_do_not_read_bodies(self):
        for status in (301, 404, 500):
            with self.subTest(status=status):
                self.response.status = status
                self.response.reason = "private-reason"
                self.assert_safe_error()
        self.response.read.assert_not_called()
        self.assertEqual(self.conn.close.call_count, 3)

    def test_connection_errors_are_sanitised(self):
        for error in (TimeoutError("private-timeout"), http.client.HTTPException("private-error")):
            with self.subTest(error=type(error).__name__):
                self.conn.getresponse.side_effect = error
                self.assert_safe_error()
        self.assertEqual(self.conn.close.call_count, 2)

    def test_invalid_envelopes_and_claims(self):
        invalid = [
            b"private-response", b"\xff", b"{}", b"[]", b"x" * 65537,
            b'{"error":"private-error"}', b'{"done":false,"message":{"content":"{}"}}',
            reply(None), reply({"route": "human"}), reply("private text"), reply("[]"),
            reply('{"route":"private"}'), reply('{"route":["human"]}'),
            reply('{"route":"delivery","extra":true}'), reply('{"route":"human","route":"return"}'),
        ]
        for index, raw in enumerate(invalid):
            with self.subTest(index=index):
                self.response.read.return_value = raw
                self.assert_safe_error()
        self.assertEqual(self.conn.close.call_count, len(invalid))
