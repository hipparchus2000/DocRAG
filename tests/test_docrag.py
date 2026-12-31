import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import docrag


class DocRAGTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.root = base / "doc"
        self.root.mkdir()
        self.cfg = docrag.Config(
            root=self.root,
            db=base / "index.sqlite",
            embed_provider="hash",
            llm_backend="none",
        )
        (self.root / "boiler.txt").write_text(
            "The Worcester Bosch Greenstar boiler flow temperature is set "
            "to 65 degrees. The thermostat is wired, with no TRVs fitted.",
            encoding="utf-8")
        (self.root / "garden.md").write_text(
            "# Garden\n\nPotatoes go in during April. The greenhouse "
            "tomatoes need watering every other day in summer.",
            encoding="utf-8")
        sub = self.root / "notes"
        sub.mkdir()
        (sub / "fpga.txt").write_text(
            "The Tang Mega board uses a Gowin FPGA. Place and route "
            "congestion rises sharply above 85 percent CLS utilisation.",
            encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_and_hybrid_search(self):
        result = docrag.index_documents(self.cfg, log=lambda m: None)
        self.assertEqual(result["documents"], 3)
        self.assertGreaterEqual(result["chunks"], 3)
        self.assertEqual(result["embed_provider"], "hash")

        hits = docrag.search(self.cfg, "boiler flow temperature thermostat")
        self.assertTrue(hits)
        self.assertEqual(hits[0].path, "boiler.txt")

        hits = docrag.search(self.cfg, "Gowin FPGA congestion CLS")
        self.assertEqual(hits[0].path, str(Path("notes") / "fpga.txt"))

    def test_incremental_and_stale_removal(self):
        docrag.index_documents(self.cfg, log=lambda m: None)
        again = docrag.index_documents(self.cfg, log=lambda m: None)
        self.assertEqual(again["indexed"], 0)
        self.assertEqual(again["skipped_unchanged"], 3)

        (self.root / "garden.md").unlink()
        (self.root / "boiler.txt").write_text(
            "Boiler serviced in October; pressure 1.5 bar cold.",
            encoding="utf-8")
        result = docrag.index_documents(self.cfg, log=lambda m: None)
        self.assertEqual(result["removed_stale"], 1)
        self.assertEqual(result["documents"], 2)
        hits = docrag.search(self.cfg, "boiler pressure bar")
        self.assertIn("1.5 bar", hits[0].text)

    def test_ask_extractive_fallback_cites_sources(self):
        docrag.index_documents(self.cfg, log=lambda m: None)
        result = docrag.ask(self.cfg, "When do potatoes go in?")
        self.assertEqual(result["backend"], "extractive")
        self.assertIn("April", result["answer"])
        self.assertTrue(result["sources"])

    def test_chunking_overlap(self):
        text = "\n\n".join(f"Paragraph {i}. " + "word " * 80
                           for i in range(12))
        chunks = docrag.chunk_text(text, size=600, overlap=100)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 700 for c in chunks))
        self.assertEqual(docrag.chunk_text(""), [])
        self.assertEqual(docrag.chunk_text("short"), ["short"])

    def test_docx_extraction(self):
        path = self.root / "letter.docx"
        xml = (
            '<?xml version="1.0"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main"><w:body>'
            "<w:p><w:r><w:t>Hello from a Word document.</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Second paragraph here.</w:t></w:r></w:p>"
            "</w:body></w:document>")
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("word/document.xml", xml)
        text = docrag.extract_text(path)
        self.assertIn("Hello from a Word document.", text)
        self.assertIn("Second paragraph", text)

    def test_html_extraction_strips_scripts(self):
        path = self.root / "page.html"
        path.write_text(
            "<html><head><script>var secret=1;</script></head>"
            "<body><h1>Title</h1><p>Visible body text.</p></body></html>",
            encoding="utf-8")
        text = docrag.extract_text(path)
        self.assertIn("Visible body text.", text)
        self.assertNotIn("secret", text)

    def test_prompt_requires_citations(self):
        hit = docrag.Hit(1, "a.txt", 0, "Some passage.", 0.5)
        prompt = docrag.build_prompt("Question?", [hit])
        self.assertIn("[1]", prompt)
        self.assertIn("only the passages", prompt)

    def test_config_file_and_overrides(self):
        cfg_path = Path(self.tmp.name) / "config.json"
        cfg_path.write_text(json.dumps(
            {"root": r"C:\doc", "llm_model": "qwen2.5:7b"}),
            encoding="utf-8")
        cfg = docrag.Config.load(cfg_path, {"llm_model": None})
        self.assertEqual(str(cfg.root), r"C:\doc")
        self.assertEqual(cfg.llm_model, "qwen2.5:7b")


if __name__ == "__main__":
    unittest.main()

class TestOfficeExtractors(unittest.TestCase):
    def _zip(self, name, files):
        import tempfile, zipfile
        from pathlib import Path
        d = Path(tempfile.mkdtemp()); p = d / name
        with zipfile.ZipFile(p, "w") as z:
            for k, v in files.items(): z.writestr(k, v)
        return p
    def test_odt_ods_xlsx(self):
        import docrag
        odt = self._zip("a.odt", {"content.xml": '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text><text:p>Hello odt world</text:p></office:text></office:body></office:document-content>'})
        self.assertIn("Hello odt world", docrag.extract_text(odt))
        xlsx = self._zip("a.xlsx", {
            "xl/sharedStrings.xml": '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>Apples</t></si></sst>',
            "xl/worksheets/sheet1.xml": '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row><c t="s"><v>0</v></c><c><v>42</v></c></row></sheetData></worksheet>'})
        t = docrag.extract_text(xlsx); self.assertIn("Apples", t); self.assertIn("42", t)
