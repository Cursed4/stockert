import numpy as np
import torch

from hcb.dataset import iter_epoch, list_shards, make_cond
from hcb.encoding import PLANES
from hcb.model import COND_DIM, HumanChessNet, count_params
from hcb.moves import NUM_MOVES
from hcb.train import lr_at


def small_model():
    return HumanChessNet(channels=16, blocks=2)


def test_forward_shapes_and_value_range():
    m = small_model().eval()
    planes = torch.rand(4, PLANES, 8, 8)
    cond = torch.rand(4, COND_DIM)
    logits, value = m(planes, cond)
    assert logits.shape == (4, NUM_MOVES)
    assert value.shape == (4,)
    assert torch.all(value.abs() <= 1.0)


def test_backward_pass_gives_gradients():
    m = small_model()
    planes = torch.rand(8, PLANES, 8, 8)
    cond = torch.rand(8, COND_DIM)
    logits, value = m(planes, cond)
    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(8, dtype=torch.long)) + value.mean()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_conditioning_changes_output():
    # The style/rating vector must affect the policy, otherwise the sliders do nothing.
    torch.manual_seed(0)
    m = small_model().eval()
    planes = torch.rand(1, PLANES, 8, 8)
    a = torch.tensor([[0.5, 0.5, 0.9, 0.1, 0.1, 0.3, 0.0]])
    b = torch.tensor([[0.5, 0.5, 0.1, 0.9, 0.1, 0.3, 0.0]])
    la, _ = m(planes, a)
    lb, _ = m(planes, b)
    assert not torch.allclose(la, lb)


def test_default_model_size_fits_design():
    m = HumanChessNet()  # 128 channels, 12 blocks
    n = count_params(m)
    assert 3_000_000 < n < 8_000_000, n


def test_make_cond_layout_and_missing_clock():
    cond = make_cond(own_elo=[2400, 800], opp_elo=[1200, 1600],
                     profile=[[0.2, 0.3, 0.4], [0.1, 0.1, 0.8]], clock=[-1.0, 7200.0])
    assert cond.shape == (2, COND_DIM)
    assert np.allclose(cond[0, :2], [1.0, 0.5])
    assert np.allclose(cond[0, 2:5], [0.2, 0.3, 0.4])
    assert cond[0, 5] == 0.0 and cond[0, 6] == 1.0      # clock missing
    assert np.isclose(cond[1, 5], 1.0) and cond[1, 6] == 0.0  # 2h = 1.0


def test_lr_schedule_warmup_and_decay():
    assert lr_at(0, 1000, 1e-3, 100) < lr_at(99, 1000, 1e-3, 100)
    assert np.isclose(lr_at(100, 1000, 1e-3, 100), 1e-3)
    assert lr_at(999, 1000, 1e-3, 100) < 1e-5


def test_checkpoint_round_trip_is_exact(tmp_path):
    m = small_model().eval()
    path = tmp_path / "ck.pt"
    torch.save({"model": m.state_dict()}, path)
    m2 = small_model().eval()
    m2.load_state_dict(torch.load(path, weights_only=False)["model"])
    planes = torch.rand(2, PLANES, 8, 8)
    cond = torch.rand(2, COND_DIM)
    a, va = m(planes, cond)
    b, vb = m2(planes, cond)
    assert torch.allclose(a, b) and torch.allclose(va, vb)


def test_loader_yields_correct_batches_and_resumes(tmp_path):
    # Build two tiny fake shards with the real array layout.
    n = 10
    rng = np.random.default_rng(0)
    for k in range(2):
        d = tmp_path / "train"
        d.mkdir(exist_ok=True)
        np.savez(d / f"shard_{k}.npz",
                 boards=np.zeros((n, 7, 12), dtype=np.uint64),
                 castle=np.zeros(n, np.uint8), ep=np.full(n, -1, np.int8),
                 rep=np.zeros(n, np.uint8), white=np.ones(n, np.uint8),
                 move=rng.integers(0, NUM_MOVES, n).astype(np.int16),
                 result=np.zeros(n, np.int8),
                 own_elo=np.full(n, 1500, np.int16), opp_elo=np.full(n, 1500, np.int16),
                 clock=np.full(n, 60.0, np.float32),
                 profile=np.full((n, 3), 0.3, np.float32),
                 tags=np.zeros(n, np.uint8), band=np.zeros(n, np.uint8),
                 game_key=np.zeros(n, np.int64))
    shards = list_shards(tmp_path / "train")
    seen = [(idx, planes.shape[0]) for (planes, cond, mv, res), idx in iter_epoch(shards, 4, 0, 0)]
    assert [idx for idx, _ in seen] == list(range(len(seen)))
    assert sum(size for _, size in seen) == 2 * n  # every position appears once per epoch
    # Two shards of 10 positions at batch 4 -> 3 batches each -> 6 batches per epoch.
    assert len(seen) == 6
    resumed = [b for _, b in iter_epoch(shards, 4, 0, 0, start_batch=2)]
    assert resumed == [2, 3, 4, 5]
