from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace
import json
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn

from diffsynth.models.wan_video_dit import WanModel
from diffsynth.models.wan_video_vae import VideoVAE38_
from diffsynth.pipelines.wan_video import model_fn_wan_video

from forward_precision import configure_wan_bf16
from gpu_vae_recompute import decode_gpu_for_loss
from stage1_p5_rgb import Stage1P5RGBBridge, path_coefficients
from stage1_wan import stage1_wan_velocity
from train_bridge import ProxyBridge, fix_reference
from training_microbatch import backward_training_batch
import train_large


class ToyStageOneBridge(Stage1P5RGBBridge):
    def __init__(self):
        nn.Module.__init__(self)
        self.theta = nn.Parameter(torch.tensor([0.2, -0.31, 0.8]))
        self.model_frames = 9
        self.rgb_l1_weight = 1.0
        self.calls = []
        self.rgb_calls = 0

    def sample_training_paths(self, count):
        return tuple(pair for _, pair in zip(range(count), [(0.75, 0.5), (0.42, 0.23)]))

    def training_latents(self, pairs):
        source = torch.linspace(0.0, 0.8, 6).reshape(1, 1, 3, 1, 2).repeat(len(pairs), 1, 1, 1, 1)
        target = torch.stack([source[i] + pair["delta"] for i, pair in enumerate(pairs)])
        return source, target, torch.full_like(source[:, :, :1], 0.11), None

    def training_endpoint(self, state, remaining, reference, context):
        noise = torch.rand_like(state) * 0.07
        time = remaining.view(-1, 1, 1, 1, 1)
        prediction = fix_reference(state + time * (torch.sin(self.theta[0] * state + self.theta[1] * time)
                                                   + self.theta[2] + noise), reference)
        self.calls.append((state.detach().clone(), remaining.clone(), prediction.detach().clone()))
        return prediction

    def rgb_pixel_loss(self, prediction, pairs):
        self.rgb_calls += 1
        return (prediction.tanh() - pairs[0]["delta"]).abs().mean()


def full_graph_loss(model, pairs):
    source, target, ref, context = model.training_latents(pairs)
    source = fix_reference(source, ref)
    times = model.sample_training_paths(len(pairs))
    t = source.new_tensor([t for t, _ in times])
    paths = [path_coefficients(t, e) for t, e in times]
    initial = model.training_endpoint(source, source.new_ones(1), ref, context)
    result = 0.2 * model.endpoint_errors(initial, target, [len(p["target"]) for p in pairs])
    for branch in range(2):
        s, amount, weight = source.new_tensor([p[branch] for p in paths]).unbind(dim=1)
        shape = (-1, 1, 1, 1, 1)
        z = source + s.view(shape) * (initial - source)
        middle = model.training_endpoint(z, 1 - s, ref, context)
        w = z + amount.view(shape) * (middle - z)
        last = model.training_endpoint(w, 1 - t, ref, context)
        counts = [len(p["target"]) for p in pairs]
        result = result + weight * model.endpoint_errors(middle, target, counts)
        result = result + 0.2 * model.endpoint_errors(last, target, counts)
    rgb = torch.stack([model.rgb_pixel_loss(initial[i:i + 1], (p,)) for i, p in enumerate(pairs)])
    return (result + rgb).mean()


class Stage1P5RGBTests(unittest.TestCase):
    pairs = ({"target": [None] * 7, "delta": 0.35}, {"target": [None] * 8, "delta": 0.72})

    def test_pdf_hand_calculation_and_normalized_path_energy(self):
        (s1, advance1, weight1), (s2, advance2, weight2) = path_coefficients(0.75, 0.5)
        for x, expected in zip((s1, s2, advance1, advance2, weight1, weight2),
                               (1 / 3, 3 / 5, 5 / 8, 3 / 8, 0.25, 0.15), strict=True):
            self.assertAlmostEqual(x, expected)
        t, t_cut = 0.75, 5 / 6
        source, target, origin = 0.1, 0.9, 0.64
        normalized = 0
        rhs = 0.2 * (origin - target) ** 2
        for (s, amount, weight), b, c in zip(((s1, advance1, weight1), (s2, advance2, weight2)),
                                              (0.67, 0.83), (0.72, 0.68), strict=True):
            z = source + s * (origin - source)
            w = z + amount * (b - z)
            end = w + (t_cut - t) / (1 - t) * (c - w)
            normalized += ((z - source) ** 2 / s + (w - z) ** 2 / (t - s)
                           + (end - w) ** 2 / (t_cut - t) + (target - end) ** 2 / (1 - t_cut)
                           - (target - source) ** 2) / 10
            rhs += weight * (b - target) ** 2 + 0.2 * (c - target) ** 2
        self.assertAlmostEqual(normalized, rhs, places=14)
        self.assertTrue(all(torch.isfinite(torch.tensor(path_coefficients(1 - 2**-53, 1 - 2**-53))).flatten()))

    def test_native_wan_time_euler_sign_and_reference(self):
        source = torch.ones((2, 1, 2, 1, 1))
        ref = torch.full((2, 1, 1, 1, 1), 0.25, dtype=torch.bfloat16)
        context = torch.zeros((2, 1, 4), dtype=torch.bfloat16)
        remaining = torch.tensor([1.0, 0.25])

        def velocity(inputs, timestep, fixed_context, checkpoint):
            self.assertEqual(inputs.dtype, torch.bfloat16)
            torch.testing.assert_close(inputs[:, :, :1], ref)
            torch.testing.assert_close(timestep.float(), torch.tensor([660., 165.]))
            self.assertIs(fixed_context, context)
            return torch.full_like(inputs, 0.5)

        fake = SimpleNamespace(bridge_start_time=0.66, predict_velocity=velocity)
        result = Stage1P5RGBBridge.training_endpoint(fake, source, remaining, ref, context)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result[:, :, :1], ref.float())
        torch.testing.assert_close(result[:, :, 1:].flatten(), 1 - 0.33 * remaining)

    def test_mask_excludes_anchor_and_discounts_tail(self):
        model = ToyStageOneBridge()
        pred = torch.tensor([5.0, 1.0, 2.0]).view(1, 1, 3, 1, 1).repeat(2, 1, 1, 1, 1)
        target = torch.zeros_like(pred)
        expected = torch.tensor([(1 + 0.5 * 4) / 1.5, (1 + 0.75 * 4) / 1.75])
        torch.testing.assert_close(model.endpoint_errors(pred, target, [7, 8]), expected)
        torch.testing.assert_close(model.endpoint_errors(pred, pred, [7, 8]), torch.zeros(2))

    def test_replay_matches_full_graph_with_stochastic_endpoint_and_scaling(self):
        for microbatch in (1, 2):
            for accumulation in (1, 2):
                with self.subTest(microbatch=microbatch, accumulation=accumulation):
                    reference, replay = ToyStageOneBridge(), ToyStageOneBridge()
                    torch.manual_seed(7)
                    graph = torch.stack([full_graph_loss(reference, self.pairs[i:i + microbatch])
                                         for i in range(0, len(self.pairs), microbatch)]).mean()
                    (graph / accumulation).backward()
                    expected_rng = torch.get_rng_state()
                    torch.manual_seed(7)
                    accelerator = SimpleNamespace(
                        gradient_accumulation_steps=accumulation,
                        backward=lambda loss: (loss / accumulation).backward(),
                    )
                    batches, components = backward_training_batch(
                        replay, self.pairs, accelerator, loss_micro_batch_size=microbatch,
                    )
                    torch.testing.assert_close(graph, torch.stack([row[0] for row in batches]).mean())
                    torch.testing.assert_close(graph, components["latent_loss"] + components["rgb_l1"])
                    torch.testing.assert_close(replay.theta.grad, reference.theta.grad, atol=3e-7, rtol=1e-5)
                    torch.testing.assert_close(torch.get_rng_state(), expected_rng)
                    self.assertEqual(replay.rgb_calls, 2)
                    for start in range(0, len(replay.calls), 6):
                        torch.testing.assert_close(replay.calls[start][2], replay.calls[start + 5][2], atol=0, rtol=0)

    def test_later_target_frames_do_not_condition_the_five_predictions(self):
        def run(pairs):
            torch.manual_seed(11)
            model = ToyStageOneBridge()
            accelerator = SimpleNamespace(gradient_accumulation_steps=1, backward=lambda loss: loss.backward())
            _, terms = backward_training_batch(model, pairs, accelerator, loss_micro_batch_size=2)
            return torch.stack([call[2] for call in model.calls[:5]]), terms["latent_loss"]
        expected, original_loss = run(self.pairs)
        predictions, loss = run(tuple(dict(x, delta=x["delta"] + 0.1) for x in self.pairs))
        torch.testing.assert_close(predictions, expected, atol=0, rtol=0)
        self.assertNotEqual(loss.item(), original_loss.item())

    def test_batched_wan_keeps_each_samples_timestep_and_gradients(self):
        torch.manual_seed(23)
        dit = WanModel(dim=48, in_dim=4, ffn_dim=96, out_dim=4, text_dim=8, freq_dim=16,
                       eps=1e-6, patch_size=(1, 2, 2), num_heads=2, num_layers=1,
                       has_image_input=False, seperated_timestep=True)
        configure_wan_bf16(dit)
        source = torch.randn(2, 4, 3, 4, 4, requires_grad=True)
        context = torch.zeros(2, 1, 8)
        times = torch.tensor([264., 440.])
        kwargs = dict(fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=False)
        expected = torch.cat([model_fn_wan_video(dit, latents=source[i:i + 1], timestep=times[i:i + 1],
                                                 context=context[i:i + 1], **kwargs) for i in range(2)])
        actual = stage1_wan_velocity(dit, source, times, context, **kwargs)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        expected_grad = torch.autograd.grad(expected.square().mean(), (source, dit.time_embedding[0].weight))
        actual_grad = torch.autograd.grad(actual.square().mean(), (source, dit.time_embedding[0].weight))
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=1e-5)

    def test_keep_vae_causal_inputs_matches_replay_output_and_gradient(self):
        torch.manual_seed(15)
        model = VideoVAE38_(dim=8, z_dim=4, dec_dim=8, num_res_blocks=1).eval().requires_grad_(False)
        vae = SimpleNamespace(model=model, scale=(torch.zeros(4), torch.ones(4)))
        source = torch.randn(1, 4, 3, 2, 2, requires_grad=True)
        a = decode_gpu_for_loss(vae, source, 'cpu')
        b = decode_gpu_for_loss(vae, source, 'cpu', replay_cache=False)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        a.square().mean().backward()
        expected = source.grad.detach().clone()
        source.grad = None
        b.square().mean().backward()
        torch.testing.assert_close(source.grad, expected, atol=0, rtol=0)
        self.assertGreater(source.grad.norm().item(), 0)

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
