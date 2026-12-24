import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from adenoma_agent.morphology_library import manifest


class MorphologySourceManifestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "sources"
        self.root.mkdir()
        self.bin = Path(self.tmp.name) / "bin"
        self.bin.mkdir()
        self._old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = str(self.bin) + os.pathsep + self._old_path
        self._write_tool(
            "pdfinfo",
            """#!/bin/sh
case "$1" in
  *first.pdf) echo 'Pages:          2'; echo 'Encrypted:      no'; echo 'Producer:       fixture';;
  *second.pdf) echo 'Pages:          1'; echo 'Encrypted:      yes';;
  *) echo 'Pages:          1';;
esac
""",
        )
        self._write_tool(
            "pdfimages",
            """#!/bin/sh
echo 'page num type width height color comp bpc enc interp object ID x-ppi y-ppi size ratio'
echo '   1   0 image 100 100 rgb 3 8 image  no  10 0 72 72 1K 1%'
""",
        )
        self._write_tool(
            "pdftotext",
            """#!/bin/sh
case "$1" in
  -f)
    case "$8" in
      *first.pdf) echo 'Sessile serrated lesion and polyp';;
      *second.pdf) echo 'plain page';;
      *) echo 'text';;
    esac
    ;;
  -bbox-layout)
    cat <<'EOF'
<!DOCTYPE html><html><body><doc>
<page width="100" height="200"><flow><block xMin="1" yMin="2" xMax="50" yMax="20"><line xMin="1" yMin="2" xMax="50" yMax="20"><word xMin="1" yMin="2" xMax="20" yMax="20">sessile</word><word xMin="21" yMin="2" xMax="50" yMax="20">serrated</word></line></block></flow></page>
<page width="100" height="200"><flow><block xMin="1" yMin="2" xMax="50" yMax="20"><line xMin="1" yMin="2" xMax="50" yMax="20"><word xMin="1" yMin="2" xMax="20" yMax="20">plain</word></line></block></flow></page>
</doc></body></html>
EOF
    ;;
esac
""",
        )

    def tearDown(self):
        os.environ["PATH"] = self._old_path
        self.tmp.cleanup()

    def _write_tool(self, name, body):
        path = self.bin / name
        path.write_text(body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def test_manifest_is_relative_hashed_and_deterministic(self):
        (self.root / "second.pdf").write_bytes(b"second source")
        (self.root / "first.pdf").write_bytes(b"first source")
        output = Path(self.tmp.name) / "artifacts" / "source_manifest.jsonl"

        rows = manifest.build_source_manifest(self.root, output)
        self.assertEqual([row["source_path"] for row in rows], ["first.pdf", "second.pdf"])
        self.assertEqual([row["page_count"] for row in rows], [2, 1])
        self.assertEqual(rows[0]["text_extraction_status"], "native_text")
        self.assertEqual(rows[0]["image_extraction_status"], "embedded")
        self.assertEqual(rows[1]["pdfinfo_encrypted"], "yes")
        self.assertEqual(len(rows[0]["sha256"]), 64)
        self.assertTrue(output.is_file())
        before = output.read_bytes()
        manifest.build_source_manifest(self.root, output)
        self.assertEqual(before, output.read_bytes())
        self.assertNotIn(str(self.root), output.read_text(encoding="utf-8"))

    def test_write_jsonl_is_atomic_and_round_trips_unicode(self):
        output = Path(self.tmp.name) / "nested" / "rows.jsonl"
        manifest.write_jsonl(output, [{"z": 1, "title": "肠道"}, {"a": [1, 2]}])
        rows = manifest.read_jsonl(output)
        self.assertEqual(rows[0]["title"], "肠道")
        self.assertEqual(output.read_text(encoding="utf-8").count("\n"), 2)
        self.assertEqual(list(output.parent.glob("*.tmp")), [])

    def test_symlink_source_cannot_escape_root(self):
        outside = Path(self.tmp.name) / "outside.pdf"
        outside.write_bytes(b"outside")
        link = self.root / "escape.pdf"
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaises(manifest.SourceManifestError):
            manifest._resolve_source(self.root, link)

    def test_missing_external_tool_fails_closed(self):
        with mock.patch.object(manifest.shutil, "which", return_value=None):
            with self.assertRaisesRegex(manifest.SourceManifestError, "pdfinfo"):
                manifest.build_source_manifest(self.root)


if __name__ == "__main__":
    unittest.main()
