"""Serialization editor types follow the native Lua annotations."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('helpers', ROOT / 'scripts/python/tools/generate_ide_helpers.py')
HELPERS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPERS)


class SerializationTypesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        api = {'Serialization': {name: {'native_function': True} for name in ['load', 'save', 'detect_format']}}
        cls.generated = HELPERS.generate(api)
        cls.ts = cls.generated[ROOT / 'ide/javascript/mimir.d.ts']

    def test_native_formats(self):
        self.assertIn(' | "onnx";', self.ts)
        self.assertIn('"ONNX";', self.ts)

    def test_options_are_typed(self):
        self.assertIn('save_optimizer?: boolean;', self.ts)
        self.assertIn('load_layer_metadata?: boolean;', self.ts)
        self.assertIn('format?: SerializationFormat, options?: SaveOptions', self.ts)

    def test_load_shorthand_and_auto(self):
        self.assertIn('format?: SerializationFormat | "auto" | LoadOptions', self.ts)

    def test_literals(self):
        self.assertEqual(HELPERS.ts_type('"auto"|nil'), '"auto" | null')


if __name__ == '__main__':
    unittest.main()
