from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace
import json
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn

from stage1_p5_rgb import Stage1P5RGBBridge
from train_bridge import ProxyBridge
from training_microbatch import backward_training_batch
import train_large


class ToyStageOneBridge(Stage1P5RGBBridge):
    def __init__(self, direction_weight):
        nn.Module.__init__(self)
        self.theta = nn.Parameter(torch.tensor([[1.0, 0.5], [0.5, 1.0], [0.8, 1.0], [1.0, -0.5], [-0.5, 1.0]]))
        self.model_frames = 5
        self.bridge_sigma = 0.0
        self.decoder_recompute = 'cpu_offload'
        self.rgb_l1_weight = 1.0
        self.velocity_direction_weight = direction_weight
        self.progresses = []
        self.backward_passes = 0
        self.encodes = 0
        self.rgb_calls = 0

    def sample_training_progresses(self):
        return (0.0, 0.1, 0.35, 0.6, 0.9)

    def training_latents(self, pairs):
        self.encodes += 1
        source = torch.zeros(len(pairs), 1, 2, 1, 2)
        return source, torch.ones_like(source), source[:, :, :1], None

    def endpoint_with_velocity(self, state, progress, reference, context, checkpoint):
        if self.backward_passes != len(self.progresses):
            raise AssertionError("A second DiT forward started before the previous backward")
        index = len(self.progresses) % 5
        self.progresses.append(progress)
        velocity = self.theta[index].view(1, 1, 1, 1, 2).expand_as(state)
        prediction = state + (1 - progress) * velocity

        def backward_done(gradient):
            self.backward_passes += 1
            return gradient

        prediction.register_hook(backward_done)
        return prediction, velocity

    def rgb_pixel_loss(self, prediction, pairs):
        self.rgb_calls += 1
        return prediction.abs().mean()


class Stage1P5RGBTests(unittest.TestCase):
    def test_each_video_backprops_five_starts_and_decodes_only_the_zero_start(self):
        accelerator = SimpleNamespace(backward=lambda loss: loss.backward())
        pairs = ({"target": [None] * 4}, {"target": [None] * 4})
        baseline, aligned = ToyStageOneBridge(0.0), ToyStageOneBridge(0.01)
        for model in (baseline, aligned):
            batches, terms = backward_training_batch(model, pairs, accelerator, loss_micro_batch_size=1)
            self.assertEqual(model.progresses, list(model.sample_training_progresses()) * 2)
            self.assertEqual((model.encodes, model.rgb_calls, model.backward_passes), (2, 2, 10))
            self.assertEqual([row[1:] for row in batches], [(None, 1, 4), (None, 1, 4)])
            expected = terms['latent_loss'] + terms['rgb_l1'] + model.velocity_direction_weight * terms['velocity_direction_loss']
            torch.testing.assert_close(torch.stack([row[0] for row in batches]).mean(), expected)
        torch.testing.assert_close(aligned.theta.grad[0], baseline.theta.grad[0])
        self.assertFalse(torch.allclose(aligned.theta.grad[1:], baseline.theta.grad[1:]))

    def test_rgb_l1_uses_real_frames_and_backpropagates_to_the_decoder_input(self):
        pred = torch.full((1, 3, 5, 1, 1), 0.5, requires_grad=True)
        fake = SimpleNamespace(decoder_recompute='cpu_offload', pipe=SimpleNamespace(
            vae=object(), device='cpu',
            preprocess_video=lambda frames, device: torch.full((1, 3, len(frames), 1, 1), -0.5),
        ))
        with patch('stage1_p5_rgb.decode_for_loss', return_value=pred) as decode:
            loss = Stage1P5RGBBridge.rgb_pixel_loss(fake, pred, ({'id': 'clip', 'target': [None] * 4},))
        decode.assert_called_once_with(fake.pipe.vae, pred, 'cpu', offload_recompute=True)
        self.assertEqual(loss.item(), 1.0)
        loss.backward()
        torch.testing.assert_close(pred.grad[:, :, :4], torch.full_like(pred[:, :, :4], 1 / 12))
        self.assertEqual(pred.grad[:, :, 4:].count_nonzero().item(), 0)
        fake.decoder_recompute = 'gpu'
        with patch('stage1_p5_rgb.decode_gpu_for_loss', return_value=pred) as candidate:
            gpu_loss = Stage1P5RGBBridge.rgb_pixel_loss(fake, pred, ({'id': 'clip', 'target': [None] * 4},))
        candidate.assert_called_once_with(fake.pipe.vae, pred, 'cpu')
        self.assertEqual(loss.item(), gpu_loss.item())

    def test_visual_conditioning_accepts_pairs_without_prompts(self):
        fake = SimpleNamespace(use_text_conditioning=False, model_frames=5, context_width=8)
        fake.encode_batch = lambda sequences, **kw: torch.ones(len(list(sequences)), 3, 1, 2, 2, dtype=torch.bfloat16)
        fake.conditions = MethodType(ProxyBridge.conditions, fake)
        _, _, context = ProxyBridge.batch_conditions(fake, ({'proxy': [None] * 5, 'reference': None},))
        self.assertEqual(context.dtype, torch.bfloat16)
        torch.testing.assert_close(context, torch.zeros(1, 1, 8, dtype=torch.bfloat16))

    def test_save_validation_publishes_both_lengths_at_the_same_step(self):
        cfg = train_large.load_large_config(Path(__file__).resolve().parents[1] / train_large.DEFAULT_CONFIG)
        size = (cfg['width'], cfg['height'])
        image = Image.new('RGB', size)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'step-000100'
            checkpoint.mkdir()
            case = ('magpie/test', Path(directory) / 'test', None, 'graybox')
            model = SimpleNamespace(eval=lambda: None, train=lambda: None, eval_conditioning_encoders=lambda: None,
                                    pipe=SimpleNamespace(device='cpu'))
            lengths = []

            def render(model, cfg, case, *, frame_range):
                count = cfg['source_frames'] if frame_range is None else frame_range[1] - frame_range[0]
                lengths.append(count)
                return [image] * count

            with patch.multiple(train_large.dist, get_rank=lambda: 0, get_world_size=lambda: 1,
                                broadcast_object_list=lambda *args, **kwargs: None, barrier=lambda: None), \
                 patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                 patch.object(train_large, 'check_memory_budget', return_value={}), \
                 patch.object(train_large, 'render_validation_case', side_effect=render), \
                 patch.object(train_large, 'save_video', side_effect=lambda frames, path, **kw: Path(path).touch()):
                train_large.validate(model, cfg, [case], checkpoint, weights='ema')
            out = Path(directory) / 'validation' / checkpoint.name
            metadata = json.loads((out / 'cases.json').read_text(encoding='utf-8'))
            self.assertEqual(lengths, [158, 32])
            self.assertEqual(metadata['optimizer_step'], 100)
            self.assertEqual(metadata['denoiser_steps'], 1)
            self.assertEqual(metadata['short_cases'][0]['source_frame_range'], [0, 32])
            self.assertNotIn('prompt', metadata['short_cases'][0])
            self.assertTrue((out / 'test.mp4').is_file())
            self.assertTrue((out / 'short/test.mp4').is_file())


if __name__ == '__main__':
    unittest.main()
