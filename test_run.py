import os
import cv2
import numpy as np
from pathlib import Path
import traceback

import streamlit_app as app


def find_two_images(images_dir):
    p = Path(images_dir)
    imgs = [x for x in p.iterdir() if x.suffix.lower() in {'.png', '.jpg', '.jpeg'}]
    imgs.sort()
    return imgs[:2]


def save_image(path, img):
    cv2.imwrite(str(path), img)


def main():
    images_dir = Path('images')
    out_dir = Path('test_output')
    out_dir.mkdir(exist_ok=True)

    imgs = find_two_images(images_dir)
    if len(imgs) < 2:
        print('Need at least two images in the `images/` folder to run the test.')
        return

    img1_p = imgs[0]
    img2_p = imgs[1]
    print('Using', img1_p, 'and', img2_p)

    img1 = cv2.imread(str(img1_p))
    img2 = cv2.imread(str(img2_p))
    if img1 is None or img2 is None:
        print('Failed to read one of the images.')
        return

    try:
        ch_metrics = app.color_histogram_similarity(img1, img2)
        ssim_score, ssim_diff = app.structural_similarity(img1, img2)
        orb_res = app.orb_keypoint_similarity(img1, img2)
        diff_overlay = app.absolute_diff_visual(img1, img2)

        # save artifacts
        save_image(out_dir / 'ssim_diff.png', cv2.cvtColor(ssim_diff, cv2.COLOR_GRAY2BGR))
        save_image(out_dir / 'orb_matches.png', orb_res.get('matches_image', np.zeros((100,100,3), dtype=np.uint8)))
        save_image(out_dir / 'diff_overlay.png', diff_overlay)

        summary = [
            f'SSIM: {ssim_score:.6f}',
            f"Mean HSV correlation: {ch_metrics.get('mean_correlation'):.6f}",
            f"ORB good matches: {orb_res.get('good_matches', 0)}",
        ]
        print('\n'.join(summary))
        with open(out_dir / 'analysis.txt', 'w') as f:
            f.write('\n'.join(summary))

        print('Artifacts written to', out_dir)
    except Exception:
        traceback.print_exc()


if __name__ == '__main__':
    main()
