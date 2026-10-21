"""Narrow audit safety tests; no policy/environment imports or execution."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('eligibility_audit',Path(__file__).with_name('AUDIT.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


class AuditSafety(unittest.TestCase):
    def test_lockbox_hash_rejected_before_io(self):
        with patch.object(Path,'open',side_effect=AssertionError('file opened')):
            with self.assertRaises(ValueError):a.sha('artifacts/lockbox_2025/panel.parquet')

    def test_lockbox_parse_rejected_before_io(self):
        with patch.object(Path,'read_text',side_effect=AssertionError('file opened')):
            with self.assertRaises(ValueError):a.read('artifacts/lockbox_2025/result.json')

    def test_mixed_year_response_rejected(self):
        with patch.object(Path,'open',side_effect=AssertionError('file opened')):
            with self.assertRaises(ValueError):
                a.sha('data/v1_external_raw/phase4_2015_2025_attempt2/yahoo/SPY/response.json')

    def test_receipt_metadata_allowed(self):
        self.assertFalse(a.closed('data/v1_external_raw/phase4_2015_2025_attempt2/yahoo/SPY/receipt.json'))

    def test_unnamed_mixed_panel_rejected(self):
        self.assertTrue(a.closed('data/v1_processed/authoritative_20260910/panel_a_core.parquet'))

    def test_frozen_source_paths_exist(self):
        for name in ['quote_daily.parquet','panel.parquet','TIMELINE.csv','SOURCES.json']:
            self.assertTrue((a.OLD/name).is_file())


if __name__=='__main__':unittest.main(verbosity=2)
