"""Whole program on the synthetic images. Skipped unless the weights (weights/ or FUSUID_WEIGHTS) are present;
the pretrained DINOv2 backbone is taken from FUSUID_DINOV2_REPO / FUSUID_DINOV2_WEIGHTS or downloaded."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fusuid.predictor import MODES, OUTLINE_HEAD, default_weights

W = default_weights()
HAVE = all((W / f).exists() for f in (MODES["main"]["weights"], OUTLINE_HEAD))
EX = Path(__file__).resolve().parents[1] / "examples"
pytestmark = pytest.mark.skipif(not HAVE, reason="model weights not found (see weights/README.md)")


@pytest.fixture(scope="module")
def images():
    sys.path.insert(0, str(EX))
    from make_synthetic import in_matrix, spindle
    a, b = EX / "synthetic_on_white.png", EX / "synthetic_in_matrix.png"
    if not a.exists():
        spindle().save(a)
    if not b.exists():
        in_matrix(spindle()).save(b)
    return [str(a), str(b)]


@pytest.fixture(scope="module")
def tool():
    from fusuid import FusuID
    return FusuID("main")


def test_fossil_tokens_equal_all_tokens_when_every_patch_is_kept(tool):
    # with all patches kept, the fossil-patch forward pass equals the plain forward pass
    torch.manual_seed(0)
    x = torch.randn(2, 3, 448, 448, device=tool.device)
    m = torch.ones(2, 32, 32, dtype=torch.bool, device=tool.device)
    with torch.no_grad():
        a, b = tool.net.features(x, None), tool.net.features(x, m)
    assert float((a - b).abs().max()) < 1e-3


def test_predict(tool, images, tmp_path):
    # full prediction: three genera, probabilities sum to one, interval probability >= 0.8; no outline on white, automatic outline in matrix; report and CSV written
    res, joint = tool.predict(images, bed=True)
    assert len(res) == 2 and joint["n_images"] == 2
    for r in res:
        assert len(r["genera"]) == 3 and all(g in tool.genera for g, _ in r["genera"])
        assert np.isclose(r["genus_probabilities"].sum(), 1, atol=1e-4) and np.isclose(r["stage_probabilities"].sum(), 1, atol=1e-4)
        a, b = r["interval"]
        assert 0 <= a <= b < 16 and r["interval_probability"] >= 0.8 - 1e-6
    assert res[0]["outline"] is None                    # white border: no outline
    assert res[1]["outline"] is not None                # matrix: outlined automatically
    text = tool.report(res, joint)
    assert "80 % interval" in text and "Joint dating of 2 images" in text
    tool.write_csv(res, tmp_path / "r.csv")
    assert (tmp_path / "r.csv").read_text(encoding="utf-8").count("\n") == 3
