"""Reusable Gradio interface. Gradio is imported only when building the app."""

import json
from pathlib import Path

from PIL import ImageDraw

from .inference import PoseEstimator

EXAMPLE_FILES = (
    "flashlight-0.jpg",
    "flashlight-776.jpg",
    "chair-250.jpg",
    "truck-407.jpg",
    "telephone-61.jpg",
    "first-aid-kit-1466.jpg",
)
HINT = "Use the full image or click two opposite corners around one object."


def select_corner(image, selection, point):
    """Keep the original image clean. Both clicked pixels belong to the box."""
    x, y = point
    if not (0 <= x < image.width and 0 <= y < image.height):
        raise ValueError("Click inside the photo.")
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    stroke = max(2, round(min(image.size) / 160))
    if len(selection) != 2:
        r = 2 * stroke
        draw.ellipse((x - r, y - r, x + r, y + r), fill="gold", outline="black")
        return preview, (x, y), "Click the opposite corner to finish the box."

    a, b = selection
    left, right = sorted((a, x))
    top, bottom = sorted((b, y))
    box = (left, top, right + 1, bottom + 1)
    draw.rectangle((left, top, right, bottom), outline="gold", width=stroke)
    return preview, box, f"Selected {right-left+1} × {bottom-top+1} px. Click to start over."


def pose_data(result, bbox):
    return {
        "success": result.success,
        "rotation": result.rotation.tolist() if result.success else None,
        "translation": result.translation.tolist() if result.success else None,
        "intrinsics": result.intrinsics.tolist(),
        "inlier_ratio": result.inlier_ratio,
        "bbox_xyxy_exclusive": list(bbox) if bbox else None,
        "image_size_hw": list(result.mask.shape),
        "convention": "X_camera = R @ X_canonical + t (OpenCV, x right, y down, z forward)",
        "translation_units": "canonical cube diagonals",
    }


def build_demo(
    estimator: PoseEstimator,
    *,
    uco3d_dir: str | Path | None = None,
    imagenet3d_photos=(),
):
    """Build the UI without launching it or searching the host for datasets.

    Pass a folder holding the six uCO3D frames and/or selected ImageNet3D
    paths. With neither argument the app accepts user uploads only.
    """
    import gradio as gr
    from gradio.processing_utils import save_bytes_to_cache

    frames = []
    if uco3d_dir is not None:
        for name in EXAMPLE_FILES:
            path = Path(uco3d_dir) / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing uCO3D demo frame: {path}")
            frames.append(str(path))
    photos = [str(path) for path in imagenet3d_photos]

    def choose(image, selection, evt: gr.SelectData):
        if image is None:
            raise gr.Error("Upload a photo first.")
        try:
            return select_corner(image, selection, evt.index)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    def estimate(image, selection, calibrated, fov, fx, fy, cx, cy):
        if image is None:
            raise gr.Error("Upload a photo first.")
        if len(selection) == 2:
            raise gr.Error("Click the opposite corner or choose Full image.")
        if calibrated:
            if None in (fx, fy, cx, cy):
                raise gr.Error("Enter all four camera parameters.")
            camera = {"intrinsics": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]}
        else:
            camera = {"fov_deg": fov}
        try:
            result = estimator.predict(image, bbox=selection or None, **camera)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        if not result.success:
            return (
                None, "No pose found. Try a tighter box with a little space around the object.",
                None, gr.update(value=None, visible=False),
            )
        data = pose_data(result, selection)
        path = save_bytes_to_cache(
            json.dumps(data, indent=2, allow_nan=False).encode(), "pose.json",
            download.GRADIO_CACHE,
        )
        return (
            result.visualize(), f"**{result.inlier_ratio:.1%}** PnP inliers",
            data, gr.update(value=path, visible=True),
        )

    def clear_result():
        return None, "", None, gr.update(value=None, visible=False)

    with gr.Blocks(title="Emergent Canonical Frame", delete_cache=(3600, 3600)) as app:
        # Keep the clean photo and click coordinates isolated per browser session.
        original = gr.State(None)
        selection = gr.State(())
        gr.Markdown("# Emergent Canonical Frame\nEstimate one object's pose from a single photo.")
        with gr.Row():
            with gr.Column():
                source = gr.Image(
                    label="Input photo", type="pil", format="png", height=360,
                    sources=["upload", "clipboard"], interactive=True,
                )
                hint = gr.Markdown(HINT)
                with gr.Row():
                    reset = gr.Button("Full image", scale=1)
                    run = gr.Button("Estimate pose", variant="primary", scale=2)
                galleries = []
                for label, files in (
                    ("Try a uCO3D example", frames),
                    ("ImageNet3D · validation", photos),
                ):
                    if files:
                        galleries.append(gr.Examples(
                            examples=files, inputs=source, label=label, cache_examples=False,
                        ))
                with gr.Accordion("Camera settings", open=False):
                    calibrated = gr.Checkbox(label="Use calibrated intrinsics")
                    fov = gr.Slider(
                        10, 160, value=60, step=1,
                        label="Horizontal field of view (degrees)",
                    )
                    with gr.Column(visible=False) as calibration:
                        gr.Markdown("Use pixel values for the full, undistorted photo.")
                        with gr.Row():
                            fx = gr.Number(label="fx", minimum=0)
                            fy = gr.Number(label="fy", minimum=0)
                        with gr.Row():
                            cx = gr.Number(label="cx")
                            cy = gr.Number(label="cy")
            with gr.Column():
                overlay = gr.Image(
                    label="Canonical axes", format="png", height=360, interactive=False,
                    buttons=["download", "fullscreen"],
                )
                gr.Markdown("**X** red · **Y** green · **Z** blue")
                status = gr.Markdown()
                download = gr.DownloadButton("Download pose JSON", visible=False)
                with gr.Accordion("Pose details", open=False):
                    gr.Markdown(
                        "The rotation maps the learned canonical frame into the OpenCV "
                        "camera frame. Translation uses the cube diagonal as one unit. "
                        "The frame is ambiguous up to the cube's 24 rotations."
                    )
                    details = gr.JSON(label="Prediction")
        if frames:
            gr.Markdown(
                "Video frames from [uCO3D](https://uco3d.github.io/) "
                "by Xingchen Liu et al. · First-aid kit from validation, "
                "other uCO3D frames from training · "
                "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"
            )

        if photos:
            gr.Markdown(
                "Local validation photos from [ImageNet3D](https://imagenet3d.github.io/) "
                "by Wufei Ma et al. · [Dataset terms]"
                "(https://github.com/wufeim/imagenet3d/blob/main/datasheet_for_dataset.md#distribution)"
            )

        outputs = [overlay, status, details, download]
        # The input event excludes programmatic updates such as the selection overlay.
        def new_photo(image):
            return image, (), HINT, *clear_result()

        targets = [original, selection, hint, *outputs]
        source.input(new_photo, source, targets, api_name="load_photo")
        for gallery in galleries:
            gallery.load_input_event.then(
                new_photo, source, targets, api_visibility="private"
            )
        source.select(
            choose, [original, selection], [source, selection, hint],
            trigger_mode="multiple", api_visibility="private",
        ).then(clear_result, outputs=outputs, api_visibility="private")
        reset.click(
            lambda image: (image, (), HINT, *clear_result()),
            original, [source, selection, hint, *outputs], api_visibility="private",
        )
        calibrated.change(
            lambda enabled: (gr.update(visible=not enabled), gr.update(visible=enabled)),
            calibrated, [fov, calibration], api_visibility="private",
        )
        camera = [calibrated, fov, fx, fy, cx, cy]
        gr.on(
            [control.input for control in camera], clear_result,
            outputs=outputs, api_visibility="private",
        )
        run.click(
            estimate, [original, selection, *camera], outputs,
            api_name="estimate", concurrency_limit=1,
        )
    return app
