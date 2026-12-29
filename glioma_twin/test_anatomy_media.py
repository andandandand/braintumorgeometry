from pathlib import Path

import numpy as np
from PIL import Image
import pytest


def test_rejects_mismatched_captions(tmp_path):
    from glioma_twin.anatomy_media import encode
    from glioma_twin.scene import _plate
    folder = tmp_path/"B01"/"C01"
    frames = folder/"frames-comparison"
    assets = folder/"omniverse"/"comparison_assets"
    frames.mkdir(parents=True)
    assets.mkdir(parents=True)
    def plate(brain):
        return _plate([0,56],1,[10,20,30,40],3,level=.2,case="C01",brain_code=brain)
    img = plate("B01")
    img.save(assets/"Caption56.png")
    img.save(frames/"day-56.png")
    a,b = encode(folder,"comparison",False,0)
    assert np.isclose(a@b,1)
    assert (folder/"comparison.webp").is_file()
    Image.new("RGB",img.size,"black").save(frames/"day-56.png")
    with pytest.raises(ValueError):
        encode(folder,"comparison",False,0)
