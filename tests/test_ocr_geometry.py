from PIL import Image

from translate_overlay.utils.misc import merge_text_images


def test_merged_crops_have_one_box_each_in_image_coordinates():
    first = Image.new("RGB", (40, 10))
    second = Image.new("RGB", (20, 5))

    merged = merge_text_images(
        [(second, (200, 50, 220, 55)), (first, (120, 30, 160, 40))],
        max_width=40,
    )

    assert len(merged) == 1
    batch = next(iter(merged.values()))
    assert batch["trd_box_list"] == [(120, 30, 160, 40), (200, 50, 220, 55)]
    assert batch["merged_box_list"] == [(0, 0, 40, 10), (0, 13, 20, 18)]
