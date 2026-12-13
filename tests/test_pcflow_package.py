"""Check the released batch-32 schedule and project-relative entry points."""
import json
from pathlib import Path
import unittest

from train_large import DEFAULT_CONFIG, load_large_config


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / 'configs/train_magpie_large_pcflow_b32.json'


class PackageTests(unittest.TestCase):
    def test_both_stages_retain_original_batch32_schedule(self):
        for stage, steps, lr, warmup, objective in [
                ('short', 1500, 2e-5, 100, 'latent_bridge'),
                ('full', 1200, 1e-5, 0, 'pcflow_internal')]:
            cfg = load_large_config(BASE_CONFIG, stage)
            self.assertEqual((cfg['micro_batch_size'], cfg['global_batch_size'],
                              cfg['gradient_accumulation_steps']), (4, 32, 1))
            self.assertEqual((cfg['max_steps'], cfg['learning_rate'],
                              cfg['loss_micro_batch_size'], cfg['objective']),
                             (steps, lr, 1, objective))
            self.assertEqual(cfg.get('lr_warmup_steps', 0), warmup)
            self.assertEqual(cfg['ema_decay'], 0.995)
            self.assertEqual((cfg['width'], cfg['height'], cfg['require_native_size']), (1344, 768, True))
            self.assertEqual(cfg['save_every'], 100)
            self.assertEqual(cfg['pcflow_loss']['segments'], 1)
            self.assertFalse(cfg['pcflow_loss']['gradient_alignment'])

    def test_config_default_paths_are_relative(self):
        cfg = json.loads((ROOT / DEFAULT_CONFIG).read_text())

        def walk(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key in ('model_dir', 'dataset_dir', 'selected_shards',
                               'prompt_index', 'output_dir', 'data_dir'):
                        if item is not None:
                            self.assertFalse(Path(item).is_absolute(), (key, item))
                            self.assertNotIn(':', item)
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)
        walk(cfg)

    def test_full_initializes_from_its_own_short_checkpoint(self):
        cfg = load_large_config(BASE_CONFIG, 'full')
        self.assertEqual(cfg['init_dit'], 'output/fastrender-pcflow2/short/last')
        self.assertNotIn('init_lora', cfg)

    def test_default_is_the_pdf_stage_one_configuration(self):
        path = ROOT / DEFAULT_CONFIG
        cfg = load_large_config(path)
        base = load_large_config(BASE_CONFIG, 'short')
        self.assertEqual(cfg['stage'], 'short')
        self.assertEqual(cfg['objective'], 'stage1_p5_rgb')
        self.assertEqual((cfg['world_size'], cfg['global_batch_size']), (8, 16))
        self.assertEqual(cfg['micro_batch_size'] * cfg['gradient_accumulation_steps'], 2)
        self.assertEqual(cfg['loss_micro_batch_size'], cfg['micro_batch_size'])
        self.assertEqual(cfg['max_steps'], 3000)
        self.assertFalse(cfg['use_text_conditioning'])
        self.assertIsNone(cfg['prompt_index'])
        self.assertEqual(cfg['allocator_reserve_gib'], 0.0)
        self.assertIn(cfg['stage1_loss']['decoder_recompute'], ('gpu', 'gpu_cache'))
        self.assertEqual(cfg['stage1_loss']['rgb_l1_weight'], 1)
        self.assertNotIn('velocity_direction_weight', cfg['stage1_loss'])
        for key in ('width', 'height', 'fps', 'frames', 'source_frames', 'validation',
                    'seed', 'lr_warmup_steps', 'learning_rate',
                    'ema_decay', 'save_every', 'inference_steps'):
            self.assertEqual(cfg[key], base[key], key)
        with self.assertRaisesRegex(ValueError, 'not configured'):
            load_large_config(path, 'full')


if __name__ == '__main__':
    unittest.main()
