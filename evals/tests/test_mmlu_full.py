"""Full-split coverage and bookkeeping; no network or model calls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import custom_tasks
import mmlu_campaign


class FullMMLUTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{'question_id': i, 'category': 'large' if i < 8 else 'small',
                      'question': f'Q{i}', 'options': ['a', 'b'], 'answer': 'A'} for i in range(10)]

    def test_full_split_retains_imbalanced_categories_and_every_id(self):
        with patch.object(custom_tasks, 'load_dataset', return_value=self.rows) as load:
            task = custom_tasks.ds_mmlu_pro_full()
        self.assertEqual(len(task.dataset), 10)
        self.assertEqual([s.id for s in task.dataset], [f'mmlu_pro_{i}' for i in range(10)])
        self.assertEqual(task.metadata['fewshot'], 0)
        self.assertEqual(task.metadata['revision'], custom_tasks.MMLU_PRO_REV)
        load.assert_called_once_with(custom_tasks.MMLU_PRO_REPO, 'default', split='test', revision=custom_tasks.MMLU_PRO_REV)

    def test_slice_uses_original_dataset_positions(self):
        with patch.object(custom_tasks, 'load_dataset', return_value=self.rows):
            task = custom_tasks.ds_mmlu_pro_full(start=7, end=12)
            self.assertEqual([s.id for s in task.dataset], ['mmlu_pro_7', 'mmlu_pro_8', 'mmlu_pro_9'])
            for start, end in [(-1, 4), (10, None), (2, 2)]:
                with self.assertRaises(ValueError):
                    custom_tasks.ds_mmlu_pro_full(start=start, end=end)

    def test_runner_forwards_full_slice_not_stratified_sample_size(self):
        import run
        with patch.object(run, 'ds_mmlu_pro_full', return_value='full') as make:
            self.assertEqual(run.resolve_tasks('ds_mmlu_pro_full', 200, start=4, end=8), ['full'])
        make.assert_called_once_with(start=4, end=8)

    def test_200_campaign_uses_balanced_sampler_and_matching_task(self):
        from types import SimpleNamespace
        samples = [SimpleNamespace(id=f'mmlu_pro_{i}', metadata={'category': f'cat{i % 14}'}) for i in range(200)]
        with tempfile.TemporaryDirectory() as root, patch.object(custom_tasks, '_build_stratified_mmlu_pro_samples', return_value=samples) as sample:
            mmlu_campaign.prepare(Path(root), 'http://unused/v1', total=200)
            plan = json.loads((Path(root) / 'plan.json').read_text())
        sample.assert_called_once_with(total=200, seed=42)
        self.assertEqual(plan['question_count'], 200)
        self.assertEqual(plan['task'], 'ds_mmlu_pro_200')
        self.assertEqual(plan['concurrency'], 4)
        self.assertEqual(len(plan['categories']), 14)
        self.assertFalse(plan['explicit_token_cap'])

    def test_missing_records_are_not_completed_or_zero_percent(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            rows = mmlu_campaign.collect(path, [{'id': 'missing', 'category': 'large'}])
            self.assertFalse(rows[0]['recorded'])
            mmlu_campaign.summarize(path, {'protocol': 'fixture', 'question_count': 10,
                'categories': {'large': 8, 'small': 2}, 'concurrency': 4}, rows, 'blocked')
            summary = json.loads((path / 'summary.json').read_text())
            self.assertIsNone(summary['accuracy_on_scored'])
            self.assertEqual(summary['recorded_questions'], 0)
            self.assertEqual(summary['scored_questions'], 0)
            self.assertEqual(summary['errored_or_unscored'], 1)


if __name__ == '__main__':
    unittest.main()
