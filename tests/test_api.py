import io
import json
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import wensu
from wensu.cli import main


class FixedEncoder:
    def __init__(self, model):
        self.model = model

    def encode(self, texts):
        return np.tile(np.array([1.0, 0.0], dtype="<f4"), (len(texts), 1))


def sample_passages(converter, path):
    from wensu.documents.parser import Passage

    yield Passage(path.read_text(), [1], "#/texts/0", "", [])


class PublicApiTest(unittest.TestCase):
    def setUp(self):
        self.context = ExitStack()
        self.addCleanup(self.context.close)
        directory = Path(self.context.enter_context(TemporaryDirectory())).resolve()
        self.db = directory / "index.sqlite"
        self.material = directory / "material.txt"
        self.material.write_text("证据材料。")
        self.query = directory / "query.txt"
        self.query.write_text("待查句子。第二句。")

    def use_fixed_documents(self):
        self.context.enter_context(patch("wensu.api.create_converter"))
        self.context.enter_context(patch("wensu.api.read_passages", sample_passages))
        self.context.enter_context(patch("wensu.api.Encoder", FixedEncoder))

    def test_public_api_and_cli_share_the_search_result(self):
        ingest = wensu.ingest
        search = wensu.search
        self.use_fixed_documents()

        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            ingest([str(self.material)], db=str(self.db))
            results = search(self.query, db=self.db)

        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")
        self.assertEqual([row["sentence"] for row in results], ["待查句子。", "第二句。"])
        candidate = results[0]["candidates"][0]
        self.assertEqual(candidate["source"], str(self.material))
        self.assertEqual(candidate["item_ref"], "#/texts/0")
        self.assertEqual(candidate["pages"], [1])

        with (
            patch.object(sys, "argv", ["wensu", "--db", str(self.db), "search", str(self.query)]),
            redirect_stdout(stdout),
        ):
            main()
        self.assertEqual([json.loads(line) for line in stdout.getvalue().splitlines()], results)

    def test_model_mismatch_is_an_api_error_and_keeps_the_cli_exit_code(self):
        ingest = wensu.ingest
        search = wensu.search
        self.use_fixed_documents()
        ingest([self.material], db=self.db)

        with self.assertRaisesRegex(ValueError, "Model differs from the index"):
            search(self.query, db=self.db, model="another-model")

        args = ["wensu", "--db", str(self.db), "--model", "another-model", "search", str(self.query)]
        stderr = io.StringIO()
        with patch.object(sys, "argv", args), redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("Model differs from the index", stderr.getvalue())
