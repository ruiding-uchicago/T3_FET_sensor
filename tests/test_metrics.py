"""Regression tests for metrics.extract_json with nested objects in prose."""

import json
import unittest

from t3_fet import metrics


class ExtractJsonTests(unittest.TestCase):
    def test_nested_object_surrounded_by_prose(self):
        answer = 'Here is the extraction: {"records": [{"sensor_type": "gas"}]} Done.'
        block = metrics.extract_json(answer)
        self.assertIsNotNone(block)
        self.assertEqual(json.loads(block), {"records": [{"sensor_type": "gas"}]})

    def test_longest_valid_object_wins(self):
        answer = 'note {"a": 1} then {"records": [{"sensor_type": "gas", "pH_value": "7"}]} end'
        block = metrics.extract_json(answer)
        self.assertEqual(json.loads(block)["records"][0]["sensor_type"], "gas")

    def test_braces_inside_strings(self):
        answer = 'result: {"records": [{"name": "a}b"}]} thanks'
        block = metrics.extract_json(answer)
        self.assertEqual(json.loads(block)["records"][0]["name"], "a}b")

    def test_no_json_returns_none(self):
        self.assertIsNone(metrics.extract_json("no object here"))
        self.assertIsNone(metrics.extract_json(""))

    def test_exact_match_with_prose_wrapped_candidate(self):
        expert = '{"records": [{"sensor_type": "gas"}]}'
        candidate = 'Extraction: {"records": [{"sensor_type": "gas"}]} Done.'
        self.assertEqual(metrics.exact_match(expert, candidate), 1.0)


if __name__ == "__main__":
    unittest.main()
