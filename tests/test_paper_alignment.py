import unittest
import torch
from config import RASplatConfig
from core.mc_stereo_human import MCStereoHuman
from lib.voxel_gaussian import VoxelGaussianRegressor
from lib.network import RASplatModel
from lib.losses import sequence_loss


class PaperAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = RASplatConfig().get_cfg()

    def test_shared_voxels_and_scene_isolation(self):
        model = VoxelGaussianRegressor(self.cfg)
        captured = []
        hook = model.voxel_feat_mlp.register_forward_pre_hook(lambda m, args: captured.append(args[0]))
        # Packed L0,L1,R0,R1. One point/view, same voxel within each scene.
        feat = torch.stack([torch.full((64, 1, 1), v) for v in [1., 10., 3., 14.]]).requires_grad_()
        xyz = torch.zeros(4, 3, 1, 1)
        xyz[2, 0] = 0.01
        depth = torch.tensor([2., 8., 4., 10.]).view(4, 1, 1, 1)
        output, stats = model._build_voxel_map(feat, xyz, depth, torch.ones_like(depth))
        hook.remove()
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0].shape[-1], 76)
        torch.testing.assert_close(captured[0][0, :64], torch.full((64,), 2.))
        torch.testing.assert_close(captured[1][0, :64], torch.full((64,), 12.))
        geometry = captured[0][0, 64:71]
        expected = torch.tensor([3., (1.+1e-8)**.5, .005, 0., 0., (.005**2+1e-8)**.5, 3.]).clone()
        expected[-1] = torch.tensor(3.).log()
        torch.testing.assert_close(geometry, expected)
        self.assertEqual(stats['dual_view_voxel_ratio'].item(), 1.)
        torch.testing.assert_close(output[0], output[2])
        output[0].sum().backward()
        self.assertGreater(feat.grad[2].abs().sum().item(), 0.)
        self.assertEqual(feat.grad[1].abs().sum().item(), 0.)

    def test_empty_scene(self):
        model = VoxelGaussianRegressor(self.cfg)
        out, stats = model._build_voxel_map(torch.zeros(2,64,1,1),torch.zeros(2,3,1,1),torch.ones(2,1,1,1),torch.zeros(2,1,1,1))
        self.assertEqual(out.abs().sum(), 0)
        self.assertTrue(all(torch.isfinite(v) for v in stats.values()))

    def test_primary_is_map_with_trainable_surrogate(self):
        logits = torch.tensor([0., 2., 1.], requires_grad=True)
        prob = logits.softmax(0).view(1,3,1,1)
        samples = torch.tensor([1., 3., 9.]).view(1,3,1,1)
        primary = MCStereoHuman._primary_disparity(prob, samples)
        self.assertEqual(primary.item(), 3.)
        primary.sum().backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0.)

    def test_geometry_gamma_and_view_sum(self):
        gt = torch.zeros(2,1,1,1)
        predictions = [torch.ones_like(gt, requires_grad=True), torch.full_like(gt, 2., requires_grad=True)]
        loss, _ = sequence_loss(predictions, gt, torch.ones_like(gt))
        torch.testing.assert_close(loss, torch.tensor(2*(.9+2)))
        loss.backward()
        self.assertIsNotNone(predictions[0].grad)
        one, _ = sequence_loss(predictions[:1], gt, torch.ones_like(gt))
        self.assertEqual(one.item(), 2.)

    def test_joint_training(self):
        model = RASplatModel(self.cfg, with_gaussian=True)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def _lr_camera_data(self, left_cx=0., right_cx=0.):
        left_intr = torch.eye(3).unsqueeze(0)
        right_intr = left_intr.clone()
        left_intr[:, 0, 2] = left_cx
        right_intr[:, 0, 2] = right_cx
        return {
            'lmain': {'intr': left_intr, 'ref_intr': right_intr},
            'rmain': {'intr': right_intr, 'ref_intr': left_intr},
        }

    def test_lr_inverse_flows(self):
        model = RASplatModel(self.cfg)
        left = torch.full((1, 1, 5, 32), 4.)
        error = model._left_right_consistency(left, -left, self._lr_camera_data())
        # Include image borders wherever the correspondence is in bounds.
        torch.testing.assert_close(error[0, :, :, :28], torch.zeros_like(error[0, :, :, :28]))
        torch.testing.assert_close(error[1, :, :, 4:], torch.zeros_like(error[1, :, :, 4:]))

    def test_lr_known_residual_and_gradients(self):
        model = RASplatModel(self.cfg)
        left = torch.full((1, 1, 5, 32), 4., requires_grad=True)
        right = torch.full_like(left, -3., requires_grad=True)
        error = model._left_right_consistency(left, right, self._lr_camera_data())
        interior = error[:, :, :, 8:24]
        torch.testing.assert_close(interior, torch.full_like(interior, 1 / self.cfg.raft.max_disp))
        interior.sum().backward()
        for flow in (left, right):
            self.assertTrue(torch.isfinite(flow.grad).all())
            self.assertGreater(flow.grad.abs().sum().item(), 0.)

    def test_lr_spatially_varying_subpixel_correspondence(self):
        model = RASplatModel(self.cfg)
        x = torch.arange(32, dtype=torch.float32).view(1, 1, 1, 32)
        # Analytic inverse coordinate maps: x_R = 1.25*x_L + 2,
        # x_L = (x_R - 2)/1.25. Linear fields interpolate exactly.
        left = (.25 * x + 2).expand(1, 1, 5, 32)
        right = ((x - 2) / 1.25 - x).expand_as(left)
        error = model._left_right_consistency(left, right, self._lr_camera_data())
        torch.testing.assert_close(error[0, :, :, :24], torch.zeros_like(error[0, :, :, :24]), atol=1e-7, rtol=0)
        torch.testing.assert_close(error[1, :, :, 2:], torch.zeros_like(error[1, :, :, 2:]), atol=1e-7, rtol=0)

    def test_lr_out_of_bounds(self):
        model = RASplatModel(self.cfg)
        left = torch.full((1, 1, 5, 32), 4.)
        error = model._left_right_consistency(left, -left, self._lr_camera_data())
        torch.testing.assert_close(error[0, :, :, 28:], torch.ones_like(error[0, :, :, 28:]))
        torch.testing.assert_close(error[1, :, :, :4], torch.ones_like(error[1, :, :, :4]))

    def test_lr_different_principal_points(self):
        model = RASplatModel(self.cfg)
        x = torch.arange(32, dtype=torch.float32).view(1, 1, 1, 32)
        left = (.25 * x + 2).expand(1, 1, 5, 32)
        right = ((x - 2) / 1.25 - x).expand_as(left)
        error = model._left_right_consistency(left, right, self._lr_camera_data(11., 14.))
        torch.testing.assert_close(error[0, :, :, :24], torch.zeros_like(error[0, :, :, :24]), atol=1e-7, rtol=0)
        torch.testing.assert_close(error[1, :, :, 2:], torch.zeros_like(error[1, :, :, 2:]), atol=1e-7, rtol=0)

    def test_legacy_stage2_checkpoint_rejected(self):
        import tempfile
        from pathlib import Path
        from lib.experiment import load_checkpoint
        model = RASplatModel(self.cfg, with_gaussian=True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "legacy.pth"
            torch.save({"network": {"gs_parm_regresser.voxel_feat_mlp.0.weight": torch.zeros(64,72)}}, path)
            with self.assertRaisesRegex(ValueError, "Legacy Stage-2"):
                load_checkpoint(path, model, "cpu", strict=False)

    def test_render_loss(self):
        from train_stage2 import Stage2Trainer
        trainer = object.__new__(Stage2Trainer)
        trainer.cfg = self.cfg
        pred = torch.zeros(1,3,16,16,requires_grad=True)
        gt = torch.ones_like(pred)
        loss, metrics = trainer._loss({'novel_view': {'img_pred':pred,'img':gt}},torch.tensor(2.))
        self.assertAlmostEqual(loss.item(), 2 + .8 + .2*metrics['loss_ssim'], places=5)
        loss.backward()
        self.assertGreater(pred.grad.abs().sum().item(), 0.)

if __name__ == '__main__':
    unittest.main()
