import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import install_language, LanguageError, polish


class LanguagePacks(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, ELOQ_PACK_DIR=folder))
        self.download = self.enterContext(patch(f"{__package__}.packs.urlopen"))
        data = (Path(__file__).parents[1] / "packs/es.zip").read_bytes()
        self.download.return_value = io.BytesIO(data)

    def test_explicit_install(self):
        with self.assertRaisesRegex(LanguageError, "--install-language es"):
            polish("hola", language="es")
        for code in ["fr", None, "../es", ""]:
            with self.assertRaises(LanguageError):
                polish("hola", language=code)
        self.download.assert_not_called()
        path = install_language("es-CO")
        self.download.return_value = io.BytesIO(b"invalid")
        with self.assertRaises(LanguageError):
            install_language("es")
        self.assertEqual(polish("hola", language="es"), "Hola.")
        self.assertTrue(path.is_file())

    def test_corrupt_pack(self):
        install_language("es").write_bytes(b"{}")
        with self.assertRaisesRegex(LanguageError, "Invalid es"):
            polish("hola", language="es")

    def test_spanish(self):
        install_language("es")
        for raw, expected in [
            ("cuánto cuesta el envío", "¿Cuánto cuesta el envío?"),
            ("hola me puedes enviar el informe mañana", "Hola, ¿me puedes enviar el informe mañana?"),
            ("eh nos vemos el lunes", "Nos vemos el lunes."),
            ("me puedes em enviar el informe", "¿Me puedes enviar el informe?"),
            ("tenemos que tenemos que salir ahora", "Tenemos que salir ahora."),
            ("no no lo hagas", "No no lo hagas."),
            ("muy muy bien", "Muy muy bien."),
            ("mi clave es dos dos tres", "Mi clave es dos dos tres."),
            ("en mil en mil novecientos", "En mil en mil novecientos."),
            ("este es el informe", "Este es el informe."),
            ("  no cobres 007  ", "  No cobres 007.  "),
        ]:
            self.assertEqual(polish(raw, language="es-419"), expected)
        for literal in ["¿Qué tal?", "¡Hola!", "sí\nno", "usa `git status`", "ve a https://ejemplo.co"]:
            self.assertEqual(polish(literal, language="es"), literal)
        self.assertEqual(polish("eh hola", 0, language="es"), "Eh hola.")
        self.assertEqual(polish("necesito eh ayuda", 0, language="es"), "Necesito eh ayuda.")
        self.assertEqual(polish("uso open ai", vocabulary=["OpenAI"], language="es"), "Uso OpenAI.")
        self.download.assert_called_once()

    def test_resident_process(self):
        install_language("es")
        requests = [{"text": "cuánto cuesta"}, {"text": "hola", "language": "fr"},
                    {"text": "we should we should go now", "language": "en-US"}, {"text": "hola"}]
        result = subprocess.run([sys.executable, "-m", __package__, "--jsonl", "--language", "es"],
                                input="\n".join(map(json.dumps, requests)), text=True,
                                capture_output=True, check=True)
        rows = list(map(json.loads, result.stdout.splitlines()))
        self.assertEqual(rows[0], {"text": "¿Cuánto cuesta?"})
        self.assertIn("error", rows[1])
        self.assertEqual(rows[2:], [{"text": "We should go now."}, {"text": "Hola."}])
