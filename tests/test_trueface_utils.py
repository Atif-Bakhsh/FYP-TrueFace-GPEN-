import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trueface_utils import (  # noqa: E402
    blend, fill_mask, missing_weights, nose_mask_from_classes, resolve_device,
)


def classes_with_nose():
    classes = np.ones((512, 512), dtype=np.int64)  # skin
    classes[240:260, 250:262] = 2  # nose
    return classes


@pytest.mark.parametrize('requested, cuda, expected', [
    ('auto', True, 'cuda'), ('auto', False, 'cpu'),
    ('cuda', True, 'cuda'), ('cuda', False, 'cpu'),
    ('cpu', True, 'cpu'),
])
def test_device_falls_back_to_cpu(requested, cuda, expected):
    assert resolve_device(requested, cuda) == expected


def test_nose_mask_covers_the_nose_and_only_its_surroundings():
    mask = nose_mask_from_classes(classes_with_nose(), (512, 512))
    assert set(np.unique(mask)) == {0, 255}
    assert (mask[240:260, 250:262] == 255).all()
    ys, xs = np.nonzero(mask)
    # Two passes with a 15 px kernel grow the region by 14 px on each side.
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (226, 273, 236, 275)


def test_nose_mask_is_resized_to_width_and_height():
    assert nose_mask_from_classes(classes_with_nose(), (300, 200)).shape == (200, 300)


def test_missing_nose_is_an_error():
    with pytest.raises(ValueError, match='No nose region'):
        nose_mask_from_classes(np.ones((512, 512), dtype=np.int64), (512, 512))


def test_fill_mask_leaves_the_input_untouched():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1, 2] = 255
    filled = fill_mask(img, mask)
    assert filled[1, 2].tolist() == [255, 255, 255]
    assert filled.sum() == 3 * 255
    assert img.sum() == 0


def test_blend_changes_only_the_masked_area():
    original = np.full((2, 2, 3), 10, dtype=np.uint8)
    inpainted = np.full((2, 2, 3), 200, dtype=np.uint8)
    mask = np.array([[255, 0], [0, 0]], dtype=np.uint8)
    out = blend(original, inpainted, mask)
    assert out[0, 0].tolist() == [200, 200, 200]
    assert out[0, 1].tolist() == [10, 10, 10]


def test_missing_weights_lists_only_absent_files(tmp_path):
    (tmp_path / 'a.pth').write_bytes(b'x')
    assert missing_weights(str(tmp_path), ('a', 'b')) == ['b.pth']
