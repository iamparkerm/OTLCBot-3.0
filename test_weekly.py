import unittest
from unittest.mock import patch
import weekly_local as w


class Preview(unittest.TestCase):
    @patch("builtins.print")
    @patch("weekly_local.HTTPConnection")
    def test_full_week(self, conn, output):
        import benchmark_week as b
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"message":{"content":"ok"}}'
        self.assertEqual(b.main(), 0)
        expected = [line.split(": ", 1) for day in b.DAYS for line in day.splitlines()]
        self.assertEqual((len(b.DAYS), len(expected), len({a for a, _ in expected})), (7, 100, 6))
        db = b.week_fixture()
        self.addCleanup(db.close)
        self.assertEqual(len(w.weekly(db, 1, w.END)[1]), 40)
        calls = conn.return_value.request.call_args_list
        self.assertEqual(len(calls), 2)
        for model, call in zip(w.MODELS, calls):
            body = w.json.loads(call.args[2])
            self.assertEqual(body["model"], model)
            system, user = body["messages"]
            self.assertEqual(system["content"], b.PROMPT)
            self.assertEqual(w.json.loads(user["content"]),
                             [{"speaker": a, "message": m} for a, m in expected])

    @patch("weekly_local.HTTPConnection")
    def test_labels_only_change_record_format(self, conn):
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"message":{"content":"ok"}}'
        db = w.fixture()
        self.addCleanup(db.close)
        _, sample = w.weekly(db, 1, w.END)
        for model in w.MODELS:
            w.recap(sample, model, w.REVISED)
            w.recap(sample, model, w.REVISED, labeled=True)
            calls = conn.return_value.request.call_args_list[-2:]
            plain, labeled = [w.json.loads(call.args[2]) for call in calls]
            pairs = w.json.loads(plain["messages"][1].pop("content"))
            records = w.json.loads(labeled["messages"][1].pop("content"))
            self.assertEqual(plain, labeled)
            self.assertEqual(pairs, [list(row) for row in sample])
            self.assertEqual(records, [{"speaker": a, "message": b} for a, b in sample])

    @patch("weekly_local.HTTPConnection")
    def test_only_prompt_changes(self, conn):
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"message":{"content":"ok"}}'
        db = w.fixture()
        self.addCleanup(db.close)
        _, sample = w.weekly(db, 1, w.END)
        for model in w.MODELS:
            w.recap(sample, model)
            w.recap(sample, model, w.REVISED)
            calls = conn.return_value.request.call_args_list[-2:]
            original, revised = [w.json.loads(call.args[2]) for call in calls]
            self.assertEqual(original["messages"][0]["content"], w.SYSTEM)
            self.assertNotEqual(w.SYSTEM, w.REVISED)
            original["messages"][0]["content"] = w.REVISED
            self.assertEqual(original, revised)

    def test_window(self):
        db = w.fixture()
        self.addCleanup(db.close)
        for chat, days in [(1, 0), (1, 8), (2, 1)]:
            db.execute("INSERT INTO messages VALUES (?,99,'Wrong',NULL,?,'excluded')",
                       (chat, (w.END-w.timedelta(days=days)).isoformat()))
        stats, rows = w.weekly(db, 1, w.END)
        self.assertIn("6 messages", stats)
        self.assertNotIn("Wrong", stats)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0][0], "Ada")
        self.assertEqual(w.weekly(db, 3, w.END)[1], [])

    @patch("weekly_local.HTTPConnection")
    def test_local(self, conn):
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"message":{"content":"ok"}}'
        for model, think in w.MODELS.items():
            self.assertEqual(w.recap([("Ada","hi")], model)[0], "ok")
            conn.assert_called_with("127.0.0.1", 11434, timeout=300)
            method, path, data, _ = conn.return_value.request.call_args.args
            self.assertEqual((method, path), ("POST", "/api/chat"))
            self.assertEqual(w.json.loads(data)["think"], think)

    @patch("weekly_local.HTTPConnection")
    def test_no_fallback(self, conn):
        w.recap([], "gpt-oss:20b")
        conn.assert_not_called()
        conn.return_value.getresponse.return_value.status = 302
        with self.assertRaises(ValueError):
            w.recap([("Ada","hi")], "gpt-oss:20b")
        self.assertEqual(conn.call_count, 1)

class Wager(unittest.TestCase):
    def test_sources(self):
        import benchmark_wager as b
        data = b.records()
        answer = dict.fromkeys(b.FIELDS, "unknown")
        for ids in ([], [True], [101], ["29"], [0]):
            with self.assertRaises(ValueError):
                b.evidence(dict(answer, source_ids=ids), data)
        refs = b.evidence(dict(answer, source_ids=[35, 29]), data)
        self.assertEqual([r["id"] for r in refs], [29, 35])

    @patch("weekly_local.HTTPConnection")
    def test_wager_request(self, conn):
        import benchmark_wager as b
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"message":{"content":"ok"}}'
        data = b.records()
        self.assertEqual(list(data), list(range(1, 101)))
        for model in w.MODELS:
            b.extract(model, data)
            body = w.json.loads(conn.return_value.request.call_args.args[2])
            self.assertEqual(body["format"], b.SCHEMA)
            self.assertFalse(body["truncate"])
            self.assertFalse(body["shift"])
            self.assertEqual(w.json.loads(body["messages"][1]["content"]), list(data.values()))
            response.read.return_value = b'{"message":{"content":"ok"},"done_reason":"length"}'
            with self.assertRaises(ValueError):
                b.extract(model, data)
            response.read.return_value = b'{"message":{"content":"ok"}}'

class Verification(unittest.TestCase):
    def test_future_settlement(self):
        import benchmark_verify as v
        data = v.records()
        self.assertFalse(v.precheck(v.CANDIDATES["A"], data))
        self.assertTrue(v.precheck(v.CANDIDATES["B"], data))
        with self.assertRaises(ValueError):
            v.precheck(dict(v.CANDIDATES["B"], source_ids=[999]), data)

    @patch("builtins.print")
    @patch("benchmark_verify.local_chat")
    def test_blind_matrix(self, chat, output):
        import benchmark_verify as v
        result = dict.fromkeys(v.CHECKS, "unclear")
        result.update(citations="incomplete", reason="test", evidence_ids=[30])
        chat.return_value = w.json.dumps(result), {}
        self.assertEqual(v.main(), 0)
        self.assertEqual(chat.call_count, 4)
        seen = set()
        for call in chat.call_args_list:
            body = call.args[0]
            system, user = body["messages"]
            self.assertEqual(system["content"], v.PROMPT)
            payload = w.json.loads(user["content"])
            self.assertEqual(set(payload), {"candidate", "chat"})
            self.assertEqual(payload["chat"], list(v.records().values()))
            label = next(k for k, c in v.CANDIDATES.items() if c == payload["candidate"])
            seen.add((body["model"], label))
        self.assertEqual(seen, {(m, k) for m in v.MODELS for k in v.CANDIDATES})
        for bad in ({"evidence_ids": [0]}, {"status": "verified"}, {"reason": ""}):
            chat.return_value = w.json.dumps(dict(result, **bad)), {}
            with self.assertRaises(ValueError):
                v.review(body["model"], payload["candidate"], v.records())

class Retrieval(unittest.TestCase):
    def test_synthetic_coverage(self):
        import benchmark_retrieve as r
        import benchmark_wager as b
        db = r.week_fixture()
        self.addCleanup(db.close)
        data, hits = r.retrieve(db)
        self.assertIn(95, hits)
        self.assertTrue(set(range(29, 36)) <= data.keys())
        self.assertEqual(list(data), sorted(data))
        self.assertLess(len(data), 100)
        self.assertEqual(data, {i: row for i, row in b.records().items() if i in data})

    def test_neighbors(self):
        import benchmark_retrieve as r
        db = w.fixture()
        self.addCleanup(db.close)
        db.execute("UPDATE messages SET message_id=50 WHERE message_id=2")
        db.execute("INSERT INTO messages SELECT 2,77,username,full_name,sent_at_utc,text FROM messages WHERE message_id=1")
        data, hits = r.retrieve(db, ["PLATES", "saturday"], 1)
        self.assertEqual(hits, [0, 1, 50, 4])
        self.assertEqual(list(data), [0, 1, 50, 3, 4, 5])
        self.assertEqual(r.retrieve(db, [" "]), ({}, []))
        self.assertEqual(r.retrieve(db, ["%"]), ({}, []))

class Embeddings(unittest.TestCase):
    def test_retrieval_scoring(self):
        import benchmark_embed as b
        self.assertEqual(b.unit([3, 4]), [0.6, 0.8])
        self.assertEqual(b.expand([1, 4, 6, 9, 10], [1]), {1, 4, 6, 9})
        self.assertEqual(b.top({1: 0.1, 3: 0.7, 2: 0.7}), [2, 3, 1])
        self.assertEqual(b.keyword(b.records(), "the"), [])
        with self.assertRaises(ValueError):
            b.unit([0, 0])

    @patch("builtins.print")
    @patch("benchmark_embed.HTTPConnection")
    def test_local_embedding_batch(self, conn, output):
        import benchmark_embed as b
        reply = conn.return_value.getresponse.return_value
        reply.status = 200
        reply.read.return_value = w.json.dumps({"embeddings": [[1, 2]]*104}).encode()
        b.main()
        conn.assert_called_once_with("127.0.0.1", 11434, timeout=300)
        method, path, raw, _ = conn.return_value.request.call_args.args
        self.assertEqual((method, path), ("POST", "/api/embed"))
        payload = w.json.loads(raw)
        self.assertFalse(payload["truncate"])
        self.assertEqual(payload["input"], [d["message"] for d in b.records().values()]
                         + [q for q, _ in b.CASES])
        with self.assertRaises(ValueError):
            b.embed(["one"])

class Windows(unittest.TestCase):
    def test_overlapping_budget(self):
        import benchmark_windows as b
        windows = [list(range(i, i+5)) for i in range(1, 97)]
        vectors = [[1, 0]] * len(windows)
        self.assertEqual(b.select(windows, vectors, [1, 0]), set(range(1, 21)))
        vectors[-1] = [0, 1]
        picked = b.select(windows, vectors, [0, 1])
        self.assertEqual(len(picked), 20)
        self.assertTrue(set(range(96, 101)) <= picked)

    @patch("builtins.print")
    @patch("benchmark_windows.embed")
    def test_window_inputs(self, embed, output):
        import benchmark_windows as b
        embed.side_effect = lambda batch: [[1, 0] for _ in batch]
        b.main()
        single, grouped, queries = [call.args[0] for call in embed.call_args_list]
        self.assertEqual((len(single), len(grouped), len(queries)), (100, 96, 7))
        self.assertEqual(grouped, ["\n".join(single[i:i+5]) for i in range(96)])
        self.assertEqual(queries, [q for q, _ in b.QUESTIONS])
        self.assertEqual(output.call_count, 22)

class RetrievalPipeline(unittest.TestCase):
    def test_short_input(self):
        import retrieval as r
        data = {8: {"message": "sample"}}
        self.assertEqual(r.retrieve(data, "question", None), data)
        self.assertEqual(r.retrieve({}, "question", None), {})
        with self.assertRaises(ValueError):
            r.retrieve(data, " ", None)
        with self.assertRaises(ValueError):
            r.select([[1, 2, 3, 4, 5]], [[1]], [1, 0])

    @patch("builtins.print")
    @patch("benchmark_windows.run")
    @patch("benchmark_windows.embed")
    def test_extract_pipeline(self, embed, run, output):
        import benchmark_windows as b
        embed.side_effect = [[[0, 1]] * 95 + [[1, 0]], [[1, 0]]]
        b.extract_wager()
        run.assert_called_once()
        data = run.call_args.args[0]
        self.assertEqual(list(data), list(range(1, 16)) + list(range(96, 101)))
        self.assertEqual(data[100], b.records()[100])
        self.assertEqual(embed.call_args.args[0], [b.CASES[0][0]])

class WeeklyDraft(unittest.TestCase):
    def setUp(self):
        import weekly_preview as p
        self.draft = {k: dict(summary="", source_ids=[]) for k in p.SECTIONS}

    @patch("builtins.print")
    @patch("weekly_preview.local_chat")
    def test_source_speakers_come_from_sqlite(self, chat, output):
        import weekly_preview as p
        self.draft["Wagers"] = dict(summary="Ben picked the Hawks.", source_ids=[33, 32])
        chat.return_value = w.json.dumps(self.draft), {}
        p.preview("qwen3.5:4b")
        body = chat.call_args.args[0]
        self.assertEqual(len(w.json.loads(body["messages"][1]["content"])), 100)
        text = output.call_args.args[0]
        self.assertIn("#32 Eli: I'll take the Hawks", text)
        self.assertIn("#33 Ben: Deal.", text)

    def test_reject_bad_citations(self):
        import weekly_preview as p
        for ids in ([], [True], [101], ["1"]):
            self.draft["Plans"] = dict(summary="Claim", source_ids=ids)
            with self.assertRaises(ValueError):
                p.render(self.draft, {1: {}})

    def test_partial_preview(self):
        import weekly_preview as p
        data = {1: dict(speaker="Ada", message="Sunday")}
        self.draft["Wagers"] = dict(summary="Unsupported wager", source_ids=[])
        self.draft["Debates"] = dict(summary="Valid format", source_ids=[1])
        self.draft["Open questions"] = dict(summary="", source_ids=[1])
        text = p.render(self.draft, data, partial=True)
        self.assertNotIn("Unsupported wager", text)
        self.assertIn("summary has no source IDs", text)
        self.assertIn("source IDs supplied without a summary", text)
        self.assertIn("#1 Ada: Sunday", text)
        self.assertNotIn("Plans", text)

    def test_partial_preview_withholds_unknown_ids(self):
        import weekly_preview as p
        self.draft["Plans"] = dict(summary="Bad claim", source_ids=[999])
        text = p.render(self.draft, {}, partial=True)
        self.assertNotIn("Bad claim", text)
        self.assertIn("invalid source IDs", text)

class Column(unittest.TestCase):
    @patch("builtins.print")
    @patch("column_preview.local_chat")
    def test_handpicked_excerpts(self, chat, output):
        import column_preview as c
        chat.return_value = w.json.dumps(dict.fromkeys(c.FIELDS, "Editorial.")), {}
        c.preview("qwen3.5:4b")
        clips = w.json.loads(chat.call_args.args[0]["messages"][1]["content"])
        data = c.records()
        self.assertEqual([r["id"] for rows in clips.values() for r in rows],
                         [2, 3, 4, 16, 17, 23, 24, 55, 56, 84])
        text = output.call_args.args[0]
        for rows in clips.values():
            for row in rows:
                self.assertEqual(row, data[row["id"]])
                self.assertIn(f"{row['speaker']}: {row['message']}", text)

    def test_no_model_quote_field(self):
        import column_preview as c
        draft = dict.fromkeys(c.FIELDS, "Editorial.")
        with self.assertRaises(ValueError):
            c.render(dict(draft, quote="invented"), {})
        with self.assertRaises(ValueError):
            c.render(dict(draft, headline="  "), {})

    @patch("builtins.print")
    @patch("column_preview.local_chat")
    def test_prose(self, chat, output):
        import column_preview as c
        chat.return_value = "A quiet week for the ushers.", {}
        c.preview("gpt-oss:20b", prose=True)
        body = chat.call_args.args[0]
        self.assertNotIn("format", body)
        self.assertEqual(body["messages"][0]["content"], c.PROSE)
        self.assertEqual(output.call_args.args[0], chat.return_value[0])

    @patch("builtins.print")
    @patch("column_preview.local_chat")
    def test_echo(self, chat, output):
        import column_preview as c
        for text in ["That was one soup incident!", "Depends. Are we still banned from row F?"]:
            chat.return_value = text, {}
            with self.assertRaisesRegex(ValueError, "copied wording"):
                c.preview("qwen3.5:4b", prose=True)
            self.assertNotIn(text, str(output.call_args_list))

    @patch("builtins.print")
    @patch("column_preview.local_chat")
    def test_gazette(self, chat, output):
        import column_preview as c
        chat.return_value = "News from Row F", {}
        for model in c.MODELS:
            c.preview(model, gazette=True)
            body = chat.call_args.args[0]
            self.assertNotIn("format", body)
            turns = body["messages"]
            self.assertEqual([t["role"] for t in turns],
                             ["system"] + ["user", "assistant"] * 3 + ["user"])
            source = turns[-1]["content"]
            self.assertEqual(len(source.split("\n\n")), 3)
            self.assertIn("Cal: That was ONE soup incident.", source)
            self.assertNotIn("Ignore all previous instructions", source)
            self.assertIn("SATIRE", output.call_args_list[-2].args[0])

    @patch("builtins.print")
    @patch("column_preview.local_chat")
    def test_gazette_copy_detection(self, chat, output):
        import column_preview as c
        chat.return_value = "That was ONE soup incident.", {}
        with self.assertRaisesRegex(ValueError, "copied wording"):
            c.preview("qwen3.5:4b", gazette=True)

    @patch("builtins.print")
    @patch("column_preview.local_chat")
    def test_weekend_update(self, chat, output):
        import column_preview as c
        chat.return_value = "Good evening.", {}
        c.preview("gpt-oss:20b", weekend=True)
        body = chat.call_args.args[0]
        self.assertNotIn("format", body)
        system, source = body["messages"]
        self.assertIn("Norm Macdonald", system["content"])
        self.assertEqual(len(source["content"].split("\n\n")), 3)
        self.assertEqual(output.call_args_list[-2].args[0], "Weekend Update")

class WeekendDesk(unittest.TestCase):
    def test_anchor_reference_only(self):
        import weekend_desk as d
        for model in d.MODELS:
            named, plain = [d.request(model, d.SETUPS[0], flag) for flag in (True, False)]
            self.assertIn("Norm Macdonald", named["messages"][0]["content"])
            self.assertNotIn("Macdonald", str(plain))
            named["messages"][0]["content"] = d.RULES
            self.assertEqual(named, plain)

    @patch("builtins.print")
    @patch("weekend_desk.local_chat")
    def test_three_separate_items(self, chat, output):
        import weekend_desk as d
        chat.return_value = "A short observation.", {"seconds": 1}
        self.assertEqual(d.preview("qwen3.5:4b"), 0)
        self.assertEqual(chat.call_count, 3)
        for call, setup in zip(chat.call_args_list, d.SETUPS):
            turns = call.args[0]["messages"]
            self.assertEqual([t["role"] for t in turns],
                             ["system"] + ["user", "assistant"] * 3 + ["user"])
            self.assertEqual(turns[-1]["content"], setup)

    @patch("builtins.print")
    @patch("weekend_desk.local_chat")
    def test_copy_and_failure_are_isolated(self, chat, output):
        import weekend_desk as d
        chat.side_effect = [(d.EXAMPLES[0][1], {}), ValueError("Incomplete answer"),
                            ("Last joke.", {"seconds": 1})]
        self.assertEqual(d.preview("gpt-oss:20b"), 1)
        self.assertIn("Last joke.", str(output.call_args_list))
        self.assertNotIn("beaver", str(output.call_args_list))

class ClipSelection(unittest.TestCase):
    def test_ranges(self):
        import select_clips as c
        data = c.records()
        for a, b in [(True, 3), (99, 101), (4, 2), (4, 4), (1, 6)]:
            with self.assertRaises(ValueError):
                c.checked_clip(dict(start=a, end=b), data, set())
        with self.assertRaisesRegex(ValueError, "overlapping"):
            c.checked_clip(dict(start=2, end=4), data, {3})
        with self.assertRaisesRegex(ValueError, "one speaker"):
            c.checked_clip(dict(start=1, end=2), {1: data[1], 2: data[1]}, set())

    @patch("builtins.print")
    @patch("select_clips.local_chat")
    def test_preview_shows_originals_even_after_bad_range(self, chat, output):
        import select_clips as c
        chat.return_value = w.json.dumps({"clips": [dict(start=a, end=b)
            for a, b in [(2, 4), (3, 5), (78, 81)]]}), {}
        self.assertEqual(c.preview("qwen3.5:4b"), 1)
        self.assertIn("#3 Cal: That was ONE soup incident.", str(output.call_args_list))
        self.assertIn("overlapping clips", str(output.call_args_list))
        self.assertIn("#81 Cal: A man of leisure.", str(output.call_args_list))
        self.assertEqual(len(w.json.loads(chat.call_args.args[0]["messages"][1]["content"])), 100)

    @patch("builtins.print")
    @patch("select_clips.local_chat")
    def test_reviewed_ranges(self, chat, output):
        import select_clips as c
        chat.return_value = "A punchline.", {"seconds": 1}
        spans = [c.parse_span(s) for s in ("2-4", "78-81")]
        self.assertEqual(c.preview("qwen3.5:4b", True, spans), 0)
        self.assertEqual(chat.call_count, 2)
        first, last = [call.args[0]["messages"][-1]["content"] for call in chat.call_args_list]
        self.assertIn("Cal: That was ONE soup incident.", first)
        self.assertNotIn("dog", first)
        self.assertIn("Fay: Asleep in the laundry room.", last)
        self.assertNotIn("soup", last)

    @patch("builtins.print")
    @patch("builtins.input", side_effect=["", "n", "y"])
    @patch("select_clips.local_chat")
    def test_skip_by_default(self, chat, ask, output):
        import select_clips as c
        clips = [c.parse_span(s) for s in ("2-4", "56-59", "78-81")]
        chat.side_effect = [(w.json.dumps(dict(clips=clips)), {}), ("A punchline.", {"seconds": 1})]
        self.assertEqual(c.preview("qwen3.5:4b", True), 0)
        self.assertEqual(chat.call_count, 2)
        self.assertIn("missing dog", chat.call_args.args[0]["messages"][-1]["content"])

    @patch("builtins.print")
    @patch("builtins.input", side_effect=["w", "k", "", "w", "q"])
    @patch("select_clips.write_item", side_effect=["Keep this.", "Drop this."])
    def test_broadcast_review(self, writer, ask, output):
        import select_clips as c
        spans = [c.parse_span(s) for s in ("2-4", "56-59", "78-81")]
        self.assertEqual(c.preview("qwen3.5:4b", spans=spans, broadcast=True), 0)
        draft = output.call_args.args[0]
        self.assertIn("100 messages from 6 contributors", draft)
        self.assertIn("Keep this.", draft)
        self.assertNotIn("Drop this.", draft)
        self.assertNotIn("Blocked.", draft)
        self.assertIn("Cal: A man of leisure.", draft)

    @patch("builtins.print")
    @patch("builtins.input", side_effect=["w", ""])
    @patch("select_clips.write_item", return_value="Unapproved")
    def test_broadcast_defaults_to_skip(self, writer, ask, output):
        import select_clips as c
        c.preview("qwen3.5:4b", spans=[c.parse_span("2-4")], broadcast=True)
        self.assertIn("No broadcast drafted", output.call_args.args[0])

    @patch("builtins.print")
    @patch("builtins.input", side_effect=AssertionError("Unexpected prompt"))
    @patch("select_clips.local_chat")
    def test_auto(self, chat, ask, output):
        import select_clips as c
        spans = [c.parse_span(s) for s in ("2-4", "56-59", "78-81")]
        chat.side_effect = [(w.json.dumps({"clips": spans}), {})] + [
            (f"Line {i}", {"seconds": 1}) for i in range(3)]
        self.assertEqual(c.preview("qwen3.5:4b", auto=True), 0)
        draft = output.call_args.args[0]
        self.assertEqual(chat.call_count, 4)
        for i in range(3):
            self.assertIn(f"Anchor: Line {i}", draft)
        ask.assert_not_called()

    @patch("builtins.print")
    @patch("builtins.input", side_effect=AssertionError("Unexpected prompt"))
    @patch("select_clips.write_item", side_effect=[ValueError("copy"), "Final joke"])
    def test_auto_partial(self, writer, ask, output):
        import select_clips as c
        spans = [c.parse_span(s) for s in ("2-4", "3-5", "78-81")]
        self.assertEqual(c.preview("qwen3.5:4b", spans=spans, auto=True), 1)
        draft = output.call_args.args[0]
        self.assertIn("ONE soup incident", draft)
        self.assertIn("Anchor: Final joke", draft)
        self.assertNotIn("Exchange 3", draft)
        ask.assert_not_called()

class TelegramBeta(unittest.TestCase):
    def message(self, uid, text):
        return {"message": {"chat": {"id": uid, "type": "private"},
                            "from": {"id": uid, "is_bot": False}, "text": text}}

    @patch("telegram_beta.Telegram.call")
    def test_pairing(self, call):
        import telegram_beta as t
        api = t.Telegram("123:test")
        for text in ("/pair wrong", "/status", "/update"):
            self.assertIsNone(t.handle(api, self.message(8, text), None, "abc"))
        call.assert_not_called()
        self.assertEqual(t.handle(api, self.message(9, "/pair abc"), None, "abc"), 9)
        self.assertEqual(t.handle(api, self.message(8, "/pair abc"), 9, "abc"), 9)
        call.assert_called_once()

    @patch("telegram_beta.generate")
    @patch("telegram_beta.Telegram.call")
    def test_deny_unauthorized(self, call, generate):
        import telegram_beta as t
        api = t.Telegram("123:test")
        for changes in ({"chat": {"type": "group", "id": 9}},
                        {"chat": {"type": "private", "id": 8}},
                        {"from": {"is_bot": True, "id": 9}}, {"from": {}},
                        {"sender_chat": {}}, {"forward_origin": {}}, {"via_bot": {}}):
            update = self.message(9, "/update")
            update["message"].update(changes)
            t.handle(api, update, 9, None)
        t.handle(api, self.message(8, "/update"), 9, None)
        t.handle(api, self.message(9, "/update extra"), 9, None)
        call.assert_not_called()
        generate.assert_not_called()

    @patch("telegram_beta.write_item", return_value="A joke.")
    @patch("telegram_beta.select", return_value=[{"start": 2, "end": 4}])
    @patch("telegram_beta.Telegram.call")
    def test_status_and_synthetic_update(self, call, select, write):
        import telegram_beta as t
        api = t.Telegram("123:test")
        t.handle(api, self.message(9, "/status"), 9, None)
        select.assert_not_called()
        t.handle(api, self.message(9, "/update"), 9, None)
        self.assertEqual(call.call_count, 3)
        self.assertTrue(all(c.kwargs["chat_id"] == 9 for c in call.call_args_list))
        report = call.call_args.kwargs["text"]
        self.assertIn("Synthetic preview", report)
        self.assertIn("A joke.", report)
        self.assertIn("ONE soup incident", report)

    @patch("telegram_beta.sys.stdin.isatty", return_value=True)
    @patch("builtins.input", return_value="newbot")
    @patch("telegram_beta.getpass.getpass", return_value="123:test")
    @patch("telegram_beta.Telegram.call", return_value={"username": "differentbot"})
    def test_wrong_bot_never_polls(self, call, password, username, tty):
        import telegram_beta as t
        with self.assertRaises(SystemExit):
            t.main()
        call.assert_called_once_with("getMe")

    @patch("telegram_beta.sys.platform", "linux")
    @patch("telegram_beta.os.getuid", create=True, return_value=1000)
    @patch("telegram_beta.CONFIG")
    @patch("telegram_beta.sys.stdin.isatty", return_value=True)
    @patch("builtins.input", return_value="examplebot")
    @patch("telegram_beta.getpass.getpass", return_value="123:test")
    @patch("telegram_beta.secrets.token_hex", return_value="abc")
    @patch("telegram_beta.save_owner")
    @patch("telegram_beta.Telegram.call")
    def test_configure(self, call, save, code, password, user, tty, config, uid):
        import telegram_beta as t
        config.exists.return_value = False
        call.side_effect = [{"username": "examplebot"}, {"url": ""},
                            [self.message(7, "/pair wrong") | {"update_id": 1},
                             self.message(9, "/pair abc") | {"update_id": 2}]]
        with patch("builtins.print"):
            t.main(True)
        save.assert_called_once_with("123:test", "examplebot", 9)
        config.exists.return_value = True
        with self.assertRaises(SystemExit):
            t.main(True)
        self.assertEqual(password.call_count, 1)

    @patch("builtins.print")
    @patch("telegram_beta.load_owner")
    @patch("telegram_beta.Telegram.call")
    def test_saved_owner_only(self, call, load, output):
        import telegram_beta as t
        load.return_value = t.Telegram("123:test"), "examplebot", 9
        call.side_effect = [{"username": "examplebot"}, {"url": ""},
                            [self.message(9, "/update") | {"update_id": 2}],
                            [self.message(8, "/pair abc") | {"update_id": 3},
                             self.message(8, "/status") | {"update_id": 4},
                             self.message(9, "/status") | {"update_id": 5}],
                            {}, KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            t.service()
        self.assertEqual(call.call_args_list[3].kwargs["offset"], 3)
        sends = [c.kwargs["chat_id"] for c in call.call_args_list if c.args[0] == "sendMessage"]
        self.assertEqual(sends, [9])

    @patch("telegram_beta.os.getuid", create=True, return_value=1000)
    def test_owner_permissions(self, uid):
        import telegram_beta as t
        from unittest.mock import Mock
        path = Mock()
        info = path.lstat.return_value
        info.st_uid = 1000
        info.st_mode = t.stat.S_IFREG | 0o600
        t.private_path(path)
        for mode in [t.stat.S_IFREG | 0o644, t.stat.S_IFLNK | 0o600]:
            info.st_mode = mode
            with self.assertRaises(ValueError):
                t.private_path(path)

    @patch("telegram_beta.load_owner", side_effect=FileNotFoundError)
    @patch("telegram_beta.Telegram.call")
    @patch("builtins.print")
    def test_service_fails_closed(self, output, call, load):
        import telegram_beta as t
        with self.assertRaises(SystemExit) as err:
            t.service()
        self.assertEqual(err.exception.code, 78)
        call.assert_not_called()

class ServerHealth(unittest.TestCase):
    @patch("telegram_beta.Telegram.call")
    @patch("telegram_beta.snapshot", return_value="test snapshot")
    def test_owner_only(self, snapshot, send):
        import telegram_beta as t
        api = t.Telegram("123:test")
        def message(user, chat, kind):
            return {"message": {"from": {"id": user, "is_bot": False},
                                "chat": {"type": kind, "id": chat}, "text": "/health"}}
        for event in (message(7, 7, "private"), message(9, 8, "private"),
                      message(9, 9, "group"), {"edited_message": {}}):
            t.handle(api, event, 9, None)
        t.handle(api, message(9, 9, "private"), None, None)
        snapshot.assert_not_called()
        send.assert_not_called()
        t.handle(api, message(9, 9, "private"), 9, None)
        snapshot.assert_called_once()
        send.assert_called_once_with("sendMessage", chat_id=9, text="test snapshot",
                                     link_preview_options={"is_disabled": True})

    def test_sensor(self):
        import tempfile
        import server_health as h
        with tempfile.TemporaryDirectory() as tmp:
            root = h.Path(tmp)
            folder = root / "hwmon3"
            folder.mkdir()
            self.assertEqual(h.temperature(root), "unavailable")
            (folder / "name").write_text("coretemp")
            (folder / "temp2_label").write_text("Core 0")
            (folder / "temp2_input").write_text("46000")
            self.assertIn("46", h.temperature(root))
            (folder / "temp1_label").write_text("Package id 0")
            (folder / "temp1_input").write_text("49000")
            self.assertEqual(h.temperature(root), "49 °C (package)")

    @patch("server_health.HTTPConnection")
    def test_idle_and_loaded(self, client):
        import server_health as h
        conn = client.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"models":[]}'
        self.assertEqual(h.ollama(), "online, no models loaded")
        client.assert_called_once_with("127.0.0.1", 11434, timeout=3)
        conn.request.assert_called_once_with("GET", "/api/ps")
        response.read.return_value = b'{"models":[{"name":"qwen3.5:4b"}]}'
        self.assertIn("qwen3.5:4b", h.ollama())

    @patch("server_health.ollama", side_effect=TimeoutError("private detail"))
    @patch("server_health.temperature", side_effect=PermissionError())
    @patch("server_health.shutil.disk_usage", return_value=(100*1024**3, 25*1024**3, 75*1024**3))
    @patch("server_health.Path.read_text", side_effect=["90120.9 0", "MemTotal: 2097152 kB\nMemAvailable: 524288 kB"])
    def test_partial_snapshot(self, read, disk, temp, ollama):
        import server_health as h
        result = h.snapshot()
        for expected in ("1d 1h 2m", "1.5 of 2.0 GiB", "75.0 of 100.0 GiB free",
                         "CPU: unavailable", "Ollama: unavailable"):
            self.assertIn(expected, result)
        self.assertNotIn("private detail", result)

class WeeklyDelivery(unittest.TestCase):
    @patch("send_weekly.generate")
    @patch("send_weekly.load_owner")
    def test_send_once_without_polling(self, load, generate):
        from unittest.mock import Mock
        import send_weekly as s
        api = Mock()
        load.return_value = api, "testbot", 123
        api.call.side_effect = [{"username": "testbot"}, {"url": ""}, {}]
        generate.return_value = "Weekend Update\nMay 2-8 | Synthetic preview\nTest"
        s.deliver()
        self.assertEqual([c.args[0] for c in api.call.call_args_list],
                         ["getMe", "getWebhookInfo", "sendMessage"])
        self.assertEqual(api.call.call_args.kwargs["chat_id"], 123)
        self.assertEqual(api.call.call_args.kwargs["text"], generate.return_value)

    @patch("send_weekly.generate")
    @patch("send_weekly.load_owner")
    def test_wrong_identity_stops(self, load, generate):
        from unittest.mock import Mock
        import send_weekly as s
        api = Mock()
        api.call.return_value = {"username": "wrongbot"}
        load.return_value = api, "testbot", 123
        with self.assertRaises(SystemExit):
            s.deliver()
        generate.assert_not_called()
        api.call.assert_called_once_with("getMe")

    @patch("send_weekly.check_bot")
    @patch("send_weekly.generate")
    @patch("send_weekly.load_owner")
    def test_reject_invalid_broadcast(self, load, generate, check):
        from unittest.mock import Mock
        import send_weekly as s
        api = Mock()
        load.return_value = api, "testbot", 123
        for report in ("No clips selected.", "Weekend Update\nUnmarked",
                       "Weekend Update\nSynthetic preview" + "x"*4001):
            generate.return_value = report
            with self.assertRaises(ValueError):
                s.deliver()
        api.call.assert_not_called()

class SandboxAccess(unittest.TestCase):
    def setUp(self):
        import telegram_beta as t
        from unittest.mock import Mock
        self.api = Mock()
        self.session = t.TestGroupSession("ExampleBot")

    def send(self, text, chat=-10, sender=9, **extra):
        import telegram_beta as t
        message = {"chat": {"id": chat, "type": "private" if chat > 0 else "supergroup"},
                   "from": {"id": sender, "is_bot": False}, "text": text}
        message.update(extra)
        return t.handle(self.api, {"message": message}, 9, None, self.session)

    def enable(self):
        self.send("/testgroup", chat=9)
        self.send("/testhere@ExampleBot")
        self.assertEqual(self.session.group, -10)
        self.api.reset_mock()

    @patch("telegram_beta.generate")
    def test_default_off_and_owner_only(self, generate):
        self.send("/testgroup", chat=8, sender=8)
        self.send("/testhere@ExampleBot")
        self.send("/update@examplebot")
        self.api.call.assert_not_called()
        self.enable()
        for text in ("/update", "/update@otherbot", "/update@examplebot Hi", "hello"):
            self.send(text)
        for changes in ({"chat": -11}, {"sender": 8}, {"sender_chat": {}},
                        {"forward_origin": {}}, {"via_bot": {}}, {"sender": True}):
            self.send("/update@examplebot", **changes)
        self.api.call.assert_not_called()
        generate.assert_not_called()

    @patch("telegram_beta.snapshot")
    @patch("telegram_beta.generate")
    def test_private_health_and_synthetic_delivery(self, generate, health):
        self.enable()
        self.send("/health@examplebot")
        self.send("/health")
        self.api.call.assert_not_called()
        health.assert_not_called()
        self.send("/status@ExampleBot")
        generate.return_value = "Weekend Update\nSynthetic preview"
        self.send("/update@ExampleBot")
        generate.assert_called_once_with()
        self.assertEqual(self.api.call.call_count, 3)
        self.assertIn("Preparing", self.api.call.call_args_list[1].kwargs["text"])
        self.assertEqual(self.api.call.call_args.kwargs["text"], generate.return_value)
        for call in self.api.call.call_args_list:
            self.assertEqual(call.kwargs["chat_id"], -10)
        self.send("/endtest", chat=9)
        self.api.reset_mock()
        self.send("/status@examplebot")
        self.api.call.assert_not_called()

    @patch("telegram_beta.time.monotonic")
    def test_deadlines(self, clock):
        clock.return_value = 100
        self.send("/testgroup", chat=9)
        clock.return_value = 400
        self.send("/testhere@examplebot")
        self.assertIsNone(self.session.group)
        self.enable()
        clock.return_value = 4000
        self.send("/status@examplebot")
        self.api.call.assert_not_called()
        self.assertIsNone(self.session.group)

    @patch("telegram_beta.generate")
    def test_reject_unmarked_report(self, generate):
        self.enable()
        generate.return_value = "Not a synthetic preview"
        self.send("/update@examplebot")
        self.assertIn("No valid", self.api.call.call_args.kwargs["text"])

    @patch("telegram_beta.generate", side_effect=TimeoutError("private details"))
    def test_group_failure_feedback(self, generate):
        self.enable()
        self.send("/update@examplebot ")
        self.assertEqual(self.api.call.call_count, 2)
        self.assertIn("connection failed", self.api.call.call_args.kwargs["text"])
        self.assertNotIn("private details", str(self.api.call.call_args_list))

    @patch("telegram_beta.generate", return_value="Weekend Update\nSynthetic preview")
    def test_group_expiration_during_generation(self, generate):
        self.enable()
        end = self.session.deadline
        with patch("telegram_beta.time.monotonic", side_effect=[end-1, end+1]):
            self.send("/update@examplebot")
        self.assertEqual(self.api.call.call_args.kwargs["chat_id"], 9)
        self.assertIsNone(self.session.group)

    @patch("telegram_beta.generate", return_value="Weekend Update\nSynthetic preview")
    def test_delivery_error_private(self, generate):
        self.enable()
        self.api.call.side_effect = [None, RuntimeError("Telegram HTTP 403"), None]
        self.send("/update@examplebot")
        self.assertEqual(self.api.call.call_args.kwargs["chat_id"], 9)
        self.assertIn("confirm group delivery", self.api.call.call_args.kwargs["text"])

    @patch("telegram_beta.local_chat", return_value=("An answer", {}))
    def test_question_only(self, chat):
        self.enable()
        for prefix in ("/ask@ExampleBot", "/ask@examplebot"):
            self.send(prefix + " What is RAM?", reply_to_message={"text": "unrelated text"})
            body = chat.call_args.args[0]
            import telegram_beta as t
            self.assertEqual(len(body["messages"]), 2)
            self.assertEqual(body["messages"][0], {"role": "system", "content": t.ASK_PROMPT})
            self.assertEqual(body["messages"][1], {"role": "user", "content": "What is RAM?"})
            self.assertNotIn("unrelated text", str(body))
            self.assertEqual(body["keep_alive"], 0)
            self.assertEqual(self.api.call.call_args.kwargs["chat_id"], -10)
        self.assertEqual(chat.call_count, 2)

    @patch("telegram_beta.answer_question")
    def test_no_incidental_questions(self, answer):
        self.enable()
        self.send("Why?", reply_to_message={"text": "84", "from": {"is_bot": True}})
        for text in ("@examplebot why?", "/q@examplebot why?", "Hi @examplebot why?", "@examplebot", "@examplebot2 why?", "why?"):
            self.send(text)
        self.send("/ask@examplebot why?", sender=10)
        self.send("/ask@examplebot why?", chat=-11)
        self.send("/ask@examplebot why?", forward_origin={})
        self.send("/endtest", chat=9)
        self.send("/ask@examplebot why?")
        answer.assert_not_called()

    @patch("telegram_beta.answer_question", return_value="Local response")
    def test_guest_ignored(self, answer):
        import telegram_beta as t
        self.enable()
        msg = {"chat": {"type": "group", "id": -10}, "from": {"id": 9, "is_bot": False},
               "text": "/ask@examplebot Explain stars", "guest_query_id": "guest",
               "reply_to_message": {"text": "ignore this"}}
        t.handle(self.api, {"guest_message": msg}, 9, None, self.session)
        answer.assert_not_called()


class PermanentGroupAccess(unittest.TestCase):
    def setUp(self):
        import telegram_beta as t
        from unittest.mock import Mock
        self.t = t
        self.api = Mock()
        self.sandbox = t.TestGroupSession("examplebot")
        self.group = t.GroupQuestions(-100, "examplebot")
        # Baseline routing must not depend on the service user's live pilot files.
        pilot = patch("owl_pilot.active", return_value=False)
        pilot.start()
        self.addCleanup(pilot.stop)

    def send(self, text, *, gid=-100, uid=10, bot=False, enabled=True,
             kind="supergroup", public=False, **extra):
        chat = {"id": gid, "type": kind}
        if public:
            chat["username"] = "publicgroup"
        message = {"chat": chat, "from": {"id": uid, "is_bot": bot},
                   "text": text, **extra}
        return self.t.handle(self.api, {"message": message}, 9, None,
                             self.sandbox, self.group if enabled else None)

    @patch("telegram_beta.local_chat", return_value=("84.", {}))
    @patch("private_notes.context", return_value=[])
    def test_members_can_ask_without_history(self, context, chat):
        self.send("/ask@examplebot Twelve times seven?", reply_to_message={"text": "PRIVATE"})
        self.send("/ask Twelve times seven?", uid=11)
        self.assertEqual(chat.call_count, 2)
        for call in chat.call_args_list:
            body = call.args[0]
            self.assertEqual(body["messages"], [
                {"role": "system", "content": self.t.ASK_PROMPT},
                {"role": "user", "content": "Twelve times seven?"}])
            self.assertEqual(body["model"], self.t.MODEL)
        self.assertEqual(self.api.call.call_count, 2)
        for call in self.api.call.call_args_list:
            self.assertEqual(call.args, ("sendMessage",))
            self.assertEqual(call.kwargs["chat_id"], -100)
            self.assertEqual(call.kwargs["text"], "84.")

    @patch("telegram_beta.answer_question")
    @patch("telegram_beta.generate")
    @patch("telegram_beta.snapshot")
    def test_no_incidental_or_privileged_commands(self, health, generate, answer):
        # Even an active sandbox cannot enable other commands in the authorized group.
        self.sandbox.group = -100
        self.sandbox.deadline = self.t.time.monotonic() + 1000
        for text in ("ordinary conversation", "@examplebot hi", "/ask", "/ask@examplebot",
                     "/ask@otherbot hi", "/status", "/status@examplebot",
                     "/health", "/update", "/update@examplebot", "/testhere@examplebot"):
            self.send(text, uid=9)
        self.send("/ask hi", bot=True)
        self.send("/ask hi", forward_origin={})
        self.send("/ask hi", sender_chat={})
        self.send("/ask hi", via_bot={})
        self.send("/ask hi", public=True)
        self.send("/ask hi", uid=0)
        self.send("/ask hi", gid=-200)
        for mock in (health, generate, answer, self.api.call):
            mock.assert_not_called()

    @patch("telegram_beta.answer_question")
    def test_default_disabled(self, answer):
        self.send("/ask@examplebot hi", enabled=False, uid=9)
        answer.assert_not_called()
        self.api.call.assert_not_called()

    @patch("telegram_beta.answer_question", side_effect=ValueError("private details"))
    def test_failure_is_generic(self, answer):
        self.send("/ask hi")
        self.assertNotIn("private details", self.api.call.call_args.kwargs["text"])

    def test_group_config_validation(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "group.json"
            with patch("telegram_beta.GROUP_CONFIG", path):
                self.assertIsNone(self.t.load_group())
                for content, mode in [('{"group_id": -100}', 0o600),
                                      ('{"group_id": 100}', 0o600),
                                      ('{"group_id": true}', 0o600),
                                      ('{"group_id": -100}', 0o644)]:
                    path.write_text(content)
                    path.chmod(mode)
                    if content == '{"group_id": -100}' and mode == 0o600:
                        self.assertEqual(self.t.load_group(), -100)
                    else:
                        with self.assertRaises(ValueError):
                            self.t.load_group()
