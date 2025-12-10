import io
from typing import Tuple

import numpy as np
import cv2
from PIL import Image
import streamlit as st
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt


@st.cache_data
def load_image(file) -> Tuple[np.ndarray, Image.Image]:
    img_pil = Image.open(file).convert("RGB")
    img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return img, img_pil


def color_histogram_similarity(img1: np.ndarray, img2: np.ndarray) -> dict:
    # Compute HSV histograms and compare using multiple metrics
    hsv1 = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)
    metrics = {}
    scores = []
    for ch in range(3):
        hist1 = cv2.calcHist([hsv1], [ch], None, [256], [0, 256])
        hist2 = cv2.calcHist([hsv2], [ch], None, [256], [0, 256])
        cv2.normalize(hist1, hist1)
        cv2.normalize(hist2, hist2)
        corr = float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL))
        chi = float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_CHISQR))
        bhat = float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA))
        metrics[f"channel_{ch}"] = {"correlation": corr, "chi_square": chi, "bhattacharyya": bhat}
        scores.append(corr)
    metrics["mean_correlation"] = float(np.mean(scores))
    return metrics


def structural_similarity(img1: np.ndarray, img2: np.ndarray) -> Tuple[float, np.ndarray]:
    # convert to grayscale and resize to the same shape if needed
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    if g1.shape != g2.shape:
        h = min(g1.shape[0], g2.shape[0])
        w = min(g1.shape[1], g2.shape[1])
        g1 = cv2.resize(g1, (w, h))
        g2 = cv2.resize(g2, (w, h))
    score, diff = ssim(g1, g2, full=True)
    diff = (diff * 255).astype("uint8")
    return float(score), diff


def orb_keypoint_similarity(img1: np.ndarray, img2: np.ndarray) -> dict:
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(5000)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)
    result = {"kp1": len(kp1), "kp2": len(kp2), "good_matches": 0}
    if des1 is None or des2 is None:
        return result
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    result["good_matches"] = len(good)
    # Create visualization for matches (draw top 50)
    try:
        img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good[:50], None, flags=2)
    except Exception:
        img_matches = np.zeros((100, 100, 3), dtype=np.uint8)
    result["matches_image"] = img_matches
    return result


def absolute_diff_visual(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    # Resize to same shape if needed
    if img1.shape != img2.shape:
        h = min(img1.shape[0], img2.shape[0])
        w = min(img1.shape[1], img2.shape[1])
        img1 = cv2.resize(img1, (w, h))
        img2 = cv2.resize(img2, (w, h))
    diff = cv2.absdiff(img1, img2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    # Heatmap
    heat = cv2.applyColorMap(cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img1, 0.6, heat, 0.4, 0)
    return overlay


def pil_from_cv2(img: np.ndarray) -> Image.Image:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)


def main():
    st.set_page_config(page_title="Image Comparison", layout="wide")
    st.title("Image Comparison and Analysis")
    st.markdown("Upload two images to compare using multiple metrics and visualizations.")

    col1, col2 = st.columns([1, 1])
    with col1:
        uploaded1 = st.file_uploader("Upload image 1", type=["png", "jpg", "jpeg"], key="img1")
    with col2:
        uploaded2 = st.file_uploader("Upload image 2", type=["png", "jpg", "jpeg"], key="img2")

    if uploaded1 and uploaded2:
        img1_cv, img1_pil = load_image(uploaded1)
        img2_cv, img2_pil = load_image(uploaded2)

        st.subheader("Preview")
        p1, p2 = st.columns(2)
        with p1:
            st.image(img1_pil, caption="Image 1", use_container_width=True)
        with p2:
            st.image(img2_pil, caption="Image 2", use_container_width=True)

        st.subheader("Metrics")
        ch_metrics = color_histogram_similarity(img1_cv, img2_cv)
        ssim_score, ssim_diff = structural_similarity(img1_cv, img2_cv)
        orb_res = orb_keypoint_similarity(img1_cv, img2_cv)

        st.metric("SSIM (Structural Similarity)", f"{ssim_score:.4f}")
        st.metric("Mean HSV Correlation", f"{ch_metrics['mean_correlation']:.4f}")
        st.metric("Good ORB Matches", orb_res.get("good_matches", 0))

        st.write("**Color Histogram (per channel)**")
        for k, v in ch_metrics.items():
            if k.startswith("channel_"):
                st.write(f"{k}: correlation={v['correlation']:.4f}, chi-square={v['chi_square']:.4f}, bhattacharyya={v['bhattacharyya']:.4f}")

        st.subheader("Visualizations")
        v1, v2, v3 = st.columns(3)
        with v1:
            try:
                ssim_vis = cv2.cvtColor(ssim_diff, cv2.COLOR_GRAY2BGR)
                st.image(pil_from_cv2(ssim_vis), caption="SSIM difference", use_container_width=True)
            except Exception:
                st.write("Could not render SSIM diff image")
        with v2:
            st.image(pil_from_cv2(orb_res.get("matches_image", np.zeros((100, 100, 3), dtype=np.uint8))), caption="ORB matches (top)", use_container_width=True)
        with v3:
            diff_overlay = absolute_diff_visual(img1_cv, img2_cv)
            st.image(pil_from_cv2(diff_overlay), caption="Difference heatmap overlay", use_container_width=True)

        st.subheader("Analysis")
        analysis = []
        analysis.append(f"SSIM indicates similarity of {ssim_score:.3f} (1.0 is identical).")
        analysis.append(f"Mean HSV correlation {ch_metrics['mean_correlation']:.3f} (higher is more similar).")
        analysis.append(f"ORB good matches: {orb_res.get('good_matches', 0)} (more matches -> more structural similarity).")
        st.write("\n".join(analysis))

        if st.button("Save analysis as text"):
            buf = io.StringIO()
            buf.write("Image Comparison Analysis\n")
            buf.write("SSIM: {:.4f}\n".format(ssim_score))
            buf.write("Mean HSV correlation: {:.4f}\n".format(ch_metrics['mean_correlation']))
            buf.write("ORB good matches: {}\n".format(orb_res.get('good_matches', 0)))
            st.download_button("Download analysis", data=buf.getvalue(), file_name="analysis.txt")


if __name__ == "__main__":
    main()
