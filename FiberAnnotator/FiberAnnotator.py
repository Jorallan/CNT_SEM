import os
import random
import tkinter as tk
import warnings
from glob import glob
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageTk
from tkinter import simpledialog

# -------------------------------------------------------------------------
# Local tools folder on sys.path (for the helpers in ./tools)
# -------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = THIS_DIR / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from customized_classes import CustomTkCanvas
from spline import Spline



# -------------------------------------------------------------------------
# Robust, repo-relative paths (no hard-coded absolute paths)
# Project root = CNT_SEM (parent of this FiberAnnotator folder)
# -------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "Datasets"

ANNOTATOR_INPUT_DIR = DATASETS_DIR / "processed" / "annotator"
ANNOTATOR_OUTPUT_CSV_DIR = ANNOTATOR_INPUT_DIR / "csv"

# Make sure these exist
ANNOTATOR_INPUT_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATOR_OUTPUT_CSV_DIR.mkdir(parents=True, exist_ok=True)

# Glob all images in the annotator input folder (any extension)
IMAGE_GLOB = str(ANNOTATOR_INPUT_DIR / "*.*")




def chaikin_smooth(points, n_iter=2):
    """
    Chaikin corner-cutting smoothing.

    points: list of [x, y] control points
    returns: smoothed list of [x, y]
    """
    pts = np.asarray(points, dtype=float)
    for _ in range(n_iter):
        if len(pts) < 3:
            break
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p = pts[i]
            q = pts[i + 1]
            Q = 0.75 * p + 0.25 * q
            R = 0.25 * p + 0.75 * q
            new_pts.extend([Q, R])
        new_pts.append(pts[-1])
        pts = np.vstack(new_pts)
    return pts.tolist()


class FiberAnnotator:
    """Tk application for annotating fibres as splines on a sequence of images.

    `root` is the Tk root and `image_paths` the list of images to annotate. Splines are
    saved as CSV files when an image is finished.
    """
    def __init__(self, root, image_paths):
        # Root / key bindings ------------------------------------------------------------------
        self.root = root

        # Move active point
        self.root.bind("<Up>", self.arrow_key)
        self.root.bind("w", self.arrow_key)
        self.root.bind("<Down>", self.arrow_key)
        self.root.bind("s", self.arrow_key)
        self.root.bind("<Left>", self.arrow_key)
        self.root.bind("a", self.arrow_key)
        self.root.bind("<Right>", self.arrow_key)
        self.root.bind("d", self.arrow_key)

        # Save image annotations & go to next image
        self.root.bind("<Return>", self.enter_key)
        self.root.bind("e", self.enter_key)

        # Finish current fibre, keep splines, clear points
        self.root.bind("<space>", self.space_key)
        self.root.bind("n", self.space_key)  # alias: 'n' for "new fibre"

        # Delete active spline
        self.root.bind("<Delete>", self.delete_key)

        # Canvas -------------------------------------------------------------------------------
        self.canvas = CustomTkCanvas(root)
        self.canvas.pack()

        # Ensure mouse wheel does zoom instead of any default panning
        for seq in (
            "<MouseWheel>",
            "<Button-4>",
            "<Button-5>",
            "<Shift-MouseWheel>",
            "<Shift-Button-4>",
            "<Shift-Button-5>",
        ):
            self.canvas.unbind(seq)

        # Mouse wheel:
        #   - plain: zoom in/out
        #   - Shift + wheel: change width of active spline
        self.canvas.bind("<MouseWheel>", self.zoom_wheel_scroll)
        self.canvas.bind("<Button-4>", self.zoom_wheel_scroll)
        self.canvas.bind("<Button-5>", self.zoom_wheel_scroll)

        self.canvas.bind("<Shift-MouseWheel>", self.mouse_wheel_scroll)
        self.canvas.bind("<Shift-Button-4>", self.mouse_wheel_scroll)
        self.canvas.bind("<Shift-Button-5>", self.mouse_wheel_scroll)

        self.canvas.tag_bind("image", "<1>", self.image_onclick)
        self.canvas.tag_bind("point", "<1>", self.point_onclick)

        # Right-click: remove last point
        self.canvas.bind("<ButtonPress-3>", self.right_mouse_button_down)
        self.canvas.bind("<ButtonRelease-3>", self.right_mouse_button_up)

        # State --------------------------------------------------------------------------------
        self.is_left_mouse_button_down = False
        self.is_right_mouse_button_down = False

        self.point_handles = []        # canvas handles for CURRENT fibre points
        self.point_coords = []         # base image coordinates [ [x,y], ... ] for CURRENT fibre
        self.active_point_handle = None

        self.splines = []              # all Spline objects for this image
        self.point_size = 4
        self.default_spline_width = 1

        # Image state
        self.pil_image_orig = None     # original PIL image (unscaled)
        self.image = None              # current PhotoImage (scaled)
        self.image_handle = None
        self.orig_w = None
        self.orig_h = None

        self.active_image_path = None
        self.image_paths = image_paths
        self.output_folder = None

        # Zoom state
        self.zoom_scale = 1.0

        # Target fibres per image (user-specified)
        self.target_fibres = None

        self.load_next_image()

    # Mouse ------------------------------------------------------------------------------------
    def right_mouse_button_down(self, event=None):
        """Right button pressed: remember it."""
        self.is_right_mouse_button_down = True

    def right_mouse_button_up(self, event=None):
        """Right button released: delete the last keypoint."""
        self.is_right_mouse_button_down = False
        self.delete_last_point()

    def zoom_wheel_scroll(self, event=None):
        """
        Zoom in/out using the mouse wheel.
        Ignore events where Shift is held; those are handled by mouse_wheel_scroll.
        """
        # Tk "state" bit 0x0001 is typically Shift
        if getattr(event, "state", 0) & 0x0001:
            return

        if getattr(event, "delta", 0) > 0 or getattr(event, "num", None) == 4:
            factor = 1.1
        else:
            factor = 1 / 1.1

        self.zoom(factor, event.x, event.y)

    def zoom(self, factor, center_x=None, center_y=None):
        """
        Apply zoom by changing zoom_scale and redrawing image + geometry.
        All geometry is stored in image coordinates and re-rendered at the new scale.
        """
        new_zoom = self.zoom_scale * factor
        # Keep zoom in a reasonable range
        if new_zoom < 0.2 or new_zoom > 5.0:
            return

        self.zoom_scale = new_zoom
        self.redraw_image()
        self.redraw_geometry()

    def mouse_wheel_scroll(self, event=None):
        """
        Change width of active spline using Shift + mouse wheel.
        """
        if self.active_spline is not None:
            delta = getattr(event, "delta", 0)
            num = getattr(event, "num", None)

            # Scroll down → thinner; scroll up → thicker
            if delta < 0 or num == 5:
                self.active_spline.width -= 1
            elif delta > 0 or num == 4:
                self.active_spline.width += 1

            if self.active_spline.width < 1:
                self.active_spline.width = 1

            self.update_active_spline()

    # Keys -------------------------------------------------------------------------------------
    def arrow_key(self, event=None):
        """Arrow / WASD key handler: move the active keypoint by one image pixel."""
        self.move_active_point(event.keysym)

    def enter_key(self, event=None):
        """
        Save all fibres (splines) for this image and move to next image.
        """
        self.save_splines()
        self.delete_all_splines()
        self.delete_all_points()
        self.load_next_image()

    def space_key(self, event=None):
        """
        Finish current fibre:
        - Keep existing spline geometry in self.splines
        - Clear current points so next click starts a new fibre
        If a target number of fibres was specified for this image and we have
        reached that number, automatically save and move to next image.
        """
        self.delete_all_points()

        if self.target_fibres is not None and len(self.splines) >= self.target_fibres:
            self.save_splines()
            self.delete_all_splines()
            self.load_next_image()

    def delete_key(self, event=None):
        """
        Delete active spline (last spline) and its points.
        """
        self.delete_active_spline()
        self.delete_all_points()

    # Actions ----------------------------------------------------------------------------------
    def point_onclick(self, event=None):
        """
        Activate the clicked point (closest oval).
        """
        if self.active_point_handle is not None:
            self.canvas.itemconfig(self.active_point_handle, fill="lime")

        x = event.x
        y = event.y
        found_type = None

        # Find closest oval (point)
        while found_type != "oval":
            x += random.randint(-1, 1)
            y += random.randint(-1, 1)

            found_handle = self.canvas.find_closest(x, y)
            found_type = self.canvas.type(found_handle)

        self.active_point_handle = found_handle
        self.canvas.itemconfig(self.active_point_handle, fill="red")

    def image_onclick(self, event=None):
        """
        Place a new point on the image.
        """
        self.place_point(event.x, event.y)

    def load_next_image(self):
        """Load the next image from the queue, or show a message and quit when none are left."""
        if self.image_paths:
            self.load_image(self.image_paths.pop(0))
        else:
            from tkinter import messagebox

            messagebox.showinfo(
                "Last image.", "Congratulations! You annotated all images."
            )
            self.quit()

    def quit(self):
        """Close the annotator window."""
        self.root.destroy()

    def save_splines(self):
        """
        Save all Spline objects for the current image as *_spline*.csv
        using Spline.save(image_id, output_folder, spline_id).

        We use the stored base (image-space) coordinates so zoom does NOT
        affect the saved geometry.
        """
        if self.active_image_path is None:
            return

        file_name_base = os.path.splitext(os.path.basename(self.active_image_path))[0]
        image_id = file_name_base.replace("_image", "")

        for spline_id, spline in enumerate(self.splines):
            base_coords = getattr(spline, "base_coordinates", None)
            if base_coords is not None and len(base_coords) >= 2:
                tmp_spline = Spline(base_coords, width=spline.width)
                tmp_spline.save(image_id, self.output_folder, spline_id)
            else:
                # Fallback to original save method if base coords are missing
                spline.save(image_id, self.output_folder, spline_id)

    def move_active_point(self, direction):
        """Move the active keypoint one image pixel in `direction` ('up', 'down', 'left', 'right' or w/a/s/d) and redraw the spline."""
        direction = direction.lower()

        if self.active_point_handle is not None and self.point_handles:
            # One pixel move in *image* coordinates
            dx_base, dy_base = 0, 0
            if direction in ("up", "w"):
                dy_base = -1
            elif direction in ("down", "s"):
                dy_base = 1
            elif direction in ("left", "a"):
                dx_base = -1
            elif direction in ("right", "d"):
                dx_base = 1

            # Which index is the active point?
            try:
                idx = self.point_handles.index(self.active_point_handle)
            except ValueError:
                return

            if idx < 0 or idx >= len(self.point_coords):
                return

            x_base, y_base = self.point_coords[idx]

            # Clamp in image coordinates
            if self.orig_w is None or self.orig_h is None:
                return

            x_new = x_base + dx_base
            y_new = y_base + dy_base

            x_new = max(0, min(self.orig_w, x_new))
            y_new = max(0, min(self.orig_h, y_new))

            self.point_coords[idx] = [x_new, y_new]

            # Move the canvas oval to the new (scaled) position
            x_draw = x_new * self.zoom_scale
            y_draw = y_new * self.zoom_scale

            x1, y1, x2, y2 = self.canvas.coords(self.active_point_handle)
            curr_x = x2
            curr_y = y2

            self.canvas.move(
                self.active_point_handle,
                x_draw - curr_x,
                y_draw - curr_y,
            )

            self.update_active_spline()

    def delete_last_point(self):
        """
        Remove the last placed point and update the active spline.
        If no points remain, also remove the active spline.
        """
        if self.last_point_handle is not None:
            if self.active_point_handle is not None:
                self.canvas.itemconfig(self.active_point_handle, fill="lime")

            # Delete last point handle from canvas and stack
            self.canvas.delete(self.point_handles.pop())
            if self.point_coords:
                self.point_coords.pop()

            if self.last_point_handle is not None:
                # Highlight new last point
                self.canvas.itemconfig(self.last_point_handle, fill="red")
                self.active_point_handle = self.last_point_handle
            else:
                # No points left → delete active spline
                self.active_point_handle = None
                self.delete_active_spline()

        self.update_active_spline()

    def delete_all_points(self):
        """Remove all keypoints of the fibre being drawn from the canvas."""
        while self.point_handles:
            self.canvas.delete(self.point_handles.pop())
        self.point_coords.clear()
        self.active_point_handle = None

    def delete_all_splines(self):
        """Remove all finished splines of the current image from the canvas."""
        while self.splines:
            spline = self.splines.pop()
            if spline.handle is not None:
                self.canvas.delete(spline.handle)

    def place_point(self, x, y, color="red"):
        """
        Add a new point. If this is the first point of a fibre, create a new spline.
        x, y are canvas (screen) coordinates; we convert to image coordinates.
        """
        if not self.point_handles:
            # start new fibre
            self.create_new_spline()

        if self.point_handles and self.active_point_handle is not None:
            # previously active point becomes lime
            self.canvas.itemconfig(self.active_point_handle, fill="lime")

        # Convert to image-space coordinates
        x_base = x / self.zoom_scale
        y_base = y / self.zoom_scale
        self.point_coords.append([x_base, y_base])

        x_draw = x_base * self.zoom_scale
        y_draw = y_base * self.zoom_scale

        self.canvas.dtag("active", "active")
        point_handle = self.canvas.create_circle(
            x_draw,
            y_draw,
            self.point_size,
            fill=color,
            outline="",
            activefill="yellow",
            tags=("point",),
        )
        self.point_handles.append(point_handle)
        self.active_point_handle = self.point_handles[-1]
        self.update_active_spline()

    def create_new_spline(self):
        """
        Create a new Spline object, inheriting width from last spline if available.
        """
        if self.active_spline is None:
            width = self.default_spline_width
        else:
            width = self.active_spline.width

        self.splines.append(Spline(width=width))

    def update_active_spline(self):
        """
        Rebuild the geometry of the active spline from current points
        (stored in image coordinates), apply smoothing, and redraw it.
        """
        n_point_handles = len(self.point_coords)

        if n_point_handles == 0:
            # no points → nothing to draw
            return

        # Determine width
        if self.active_spline is None:
            width = self.default_spline_width
        else:
            width = self.active_spline.width

        # With only 1 point, remove any line for active spline
        if n_point_handles == 1:
            if self.active_spline is not None and self.active_spline.handle is not None:
                self.canvas.delete(self.active_spline.handle)
            return

        # Smooth the axis in image coordinates
        coordinates = chaikin_smooth(self.point_coords, n_iter=2)

        # Remove previous representation of active spline
        self.delete_active_spline()

        # Create new spline, store base coordinates, and draw in scaled coordinates
        new_spline = Spline(coordinates, width=width)
        new_spline.base_coordinates = coordinates  # image-space coords

        # IMPORTANT: pass list-of-[x,y] pairs, not flat list
        scaled_coords = [[x * self.zoom_scale, y * self.zoom_scale] for x, y in coordinates]

        new_spline.handle = self.canvas.create_spline(
            scaled_coords, width=width, stipple="gray50", tags=("spline",)
        )
        self.canvas.tag_lower(new_spline.handle)
        self.canvas.tag_lower(self.image_handle)
        self.splines.append(new_spline)

    def delete_active_spline(self):
        """
        Remove the last spline in self.splines from canvas and list.
        """
        if self.active_spline is not None:
            spline = self.splines.pop()
            if spline.handle is not None:
                self.canvas.delete(spline.handle)

    def load_image(self, image_path):
        """
        Load a new image into the canvas and reset state for that image.
        """
        self.output_folder = str(ANNOTATOR_OUTPUT_CSV_DIR)
        self.active_image_path = image_path
        # Original PIL image (image-space reference)
        self.pil_image_orig = Image.open(image_path)
        self.orig_w, self.orig_h = self.pil_image_orig.size

        # Reset per-image state
        self.zoom_scale = 1.0
        self.delete_all_points()
        self.delete_all_splines()
        self.splines = []
        self.point_coords = []

        # Draw at initial zoom
        self.redraw_image()
        self.redraw_geometry()

        # Ask user how many fibres to annotate for this image
        self.target_fibres = simpledialog.askinteger(
            "Fibres for this image",
            "How many fibres do you want to annotate for this image?\n"
            "(Cancel or leave empty for unlimited)",
            minvalue=1,
        )

    def redraw_image(self):
        """
        Redraw the image at the current zoom scale.
        """
        if self.pil_image_orig is None:
            return

        w = int(self.orig_w * self.zoom_scale)
        h = int(self.orig_h * self.zoom_scale)
        if w < 1 or h < 1:
            return

        pil_scaled = self.pil_image_orig.resize((w, h), Image.LANCZOS)
        self.image = ImageTk.PhotoImage(pil_scaled)
        self.canvas.configure(width=w, height=h)

        if self.image_handle is not None:
            self.canvas.delete(self.image_handle)

        # Draw image at top-left
        self.image_handle = self.canvas.create_image(
            0, 0, image=self.image, anchor="nw", tags=("image",)
        )

    def redraw_geometry(self):
        """
        Redraw all splines and current points according to zoom_scale.
        """
        # Remove existing geometry visuals
        self.canvas.delete("spline")
        self.canvas.delete("point")

        # Redraw splines
        for spline in self.splines:
            base_coords = getattr(spline, "base_coordinates", None)
            if base_coords is None or len(base_coords) < 2:
                continue

            # IMPORTANT: again use list-of-[x,y] pairs
            scaled_coords = [[x * self.zoom_scale, y * self.zoom_scale] for x, y in base_coords]

            spline.handle = self.canvas.create_spline(
                scaled_coords, width=spline.width, stipple="gray50", tags=("spline",)
            )
            self.canvas.tag_lower(spline.handle)
            self.canvas.tag_lower(self.image_handle)

        # Redraw current fibre points
        self.point_handles = []
        for i, (x_base, y_base) in enumerate(self.point_coords):
            color = "red" if i == len(self.point_coords) - 1 else "lime"
            x_draw = x_base * self.zoom_scale
            y_draw = y_base * self.zoom_scale
            handle = self.canvas.create_circle(
                x_draw,
                y_draw,
                self.point_size,
                fill=color,
                outline="",
                activefill="yellow",
                tags=("point",),
            )
            self.point_handles.append(handle)

        self.active_point_handle = self.point_handles[-1] if self.point_handles else None

    # Properties ------------------------------------------------------------------------------  
    @property
    def last_point_handle(self):
        """Canvas handle of the most recent keypoint, or None."""
        if self.point_handles:
            return self.point_handles[-1]
        else:
            return None

    @property
    def active_spline(self):
        """The spline currently being edited (the last one), or None."""
        if self.splines:
            return self.splines[-1]
        else:
            return None

    @property
    def image_size(self):
        """Original (width, height) of the loaded image in px, or None before an image is loaded."""
        if self.orig_w is None or self.orig_h is None:
            return None
        else:
            return self.orig_w, self.orig_h


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Fiber Annotator")

    # Collect only real image files, ignore JSON, etc.
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp"):
        image_paths.extend(
            glob(os.path.join(str(ANNOTATOR_INPUT_DIR), ext))
        )
    image_paths.sort()


    # Skip files that already have spline CSVs
    image_paths_to_process = []
    for image_path in image_paths:
        image_name = os.path.splitext(os.path.basename(image_path))[0].replace(
            "_image", ""
        )

        # Look for existing spline CSVs in the global annotator CSV dir
        auxiliary_files_data = glob(
            os.path.join(ANNOTATOR_OUTPUT_CSV_DIR, image_name + "_spline*.csv")
        )

        num_auxiliary_files = len(auxiliary_files_data)

        if num_auxiliary_files == 0:
            image_paths_to_process.append(image_path)
        else:
            warnings.warn(
                "Skipped file because it already has auxiliary files: "
                + image_path,
                UserWarning,
            )
    ANNOTATOR_OUTPUT_CSV_DIR.mkdir(parents=True, exist_ok=True)
    fiber_annotator = FiberAnnotator(root, image_paths_to_process)
    root.mainloop()
