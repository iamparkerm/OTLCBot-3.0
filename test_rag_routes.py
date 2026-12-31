import json
import unittest
from unittest.mock import patch

import rag_routes as r


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.data = r.h.load_fixture()
        self.cases = list(r.cases(self.data))

    def test_expected(self):
        self.assertEqual([c["expected"] for c in self.cases[:20]],
                         [()] * 4 + [("notes",)] * 12 + [r.SOURCES] * 4)
        self.assertEqual(set(c["expected"] for c in self.cases), set(r.ROUTES.values()))

    def test_equivalence(self):
        for name, expected in r.ROUTES.items():
            self.assertEqual(r.decode("route", json.dumps(dict(route=name))), expected)
            flags = {key: key in expected for key in r.SOURCES}
            self.assertEqual(r.decode("flags", json.dumps(flags)), expected)

    def run_case(self, number, raw):
        case = self.cases[number-1]
        with patch.object(r, "chat", return_value=dict(role="assistant", content=raw)) as chat:
            row = r.trial("test", False, "route", case, self.data, lambda q: {"Field kit": "test"})
            args = chat.call_args
            self.assertFalse(args.args[3])
            self.assertEqual(args.args[2][-1]["content"], case["question"])
            self.assertEqual(args.kwargs["schema"], r.contract("route")[1])
            return row

    def test_invalid(self):
        for raw in ('{}', '{"route":"bad"}', '{"route":"solve","route":"notes"}',
                    '```json\n{"route":"notes"}\n```'):
            row = self.run_case(3, raw)
            self.assertFalse(row["exact"])
            self.assertEqual(row["actions"], [])
        with self.assertRaises(ValueError):
            r.decode("flags", '{"notes":1,"memory":true,"inventory":false}')

    def test_selection(self):
        self.assertTrue(self.run_case(3, '{"route":"solve"}')["exact"])
        self.assertEqual(self.run_case(3, '{"route":"memory"}')["extra"], ["memory"])
        self.assertEqual(self.run_case(17, '{"route":"notes"}')["missed"], ["inventory", "memory"])
        row = self.run_case(17, '{"route":"notes+memory+inventory"}')
        self.assertTrue(row["exact"])
        self.assertEqual(row["actions"], ["search_knowledge", "memory", "read_models"])
