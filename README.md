
# Image Comparison — Student Project

This is a small Streamlit app that compares two images and shows similarity metrics and visualizations. It is intended as a simple college project.

What the app does
- Upload two images and view them side-by-side.
- Computes color histogram similarity (HSV), structural similarity (SSIM), and ORB keypoint matching.
- Shows visual outputs: SSIM difference image, ORB match visualization, and a difference heatmap overlay.

How to run (basic)

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Start the app:

```bash
.venv/bin/streamlit run streamlit_app.py
```

Testing end-to-end (quick)
- Place at least two images in the `images/` folder.
- Run the included test script to process the first two images automatically and save results to `test_output/`:

```bash
.venv/bin/python3 test_run.py
```

Suggested features to add (ideas)
- Add more metrics: perceptual hashing (pHash), feature descriptors like SIFT (if available), or SSIM per-channel.
- Allow batch processing of folders and export a CSV report of metrics.
- Add image alignment (homography) before comparing for images of the same scene.
- Add thresholds and a simple pass/fail or similarity score for automated checks.

Git commands to upload to GitHub (replace placeholders):

```bash
git init
git add .
git commit -m "Student: Add image comparison Streamlit app"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
git push -u origin main
```

Deploy on Streamlit Cloud

1. Push code to GitHub (see commands above).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "New app", choose the repository and branch, and set the main file to `streamlit_app.py`.

If you want, I can help push this repository to GitHub or add any of the suggested features.
