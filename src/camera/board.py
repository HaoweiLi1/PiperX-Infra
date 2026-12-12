"""The ChArUco board of the hand-eye calibration: find it in a picture, and print it.

Input: config/camera.yaml `board` (squares, sizes in metres, marker dictionary) and an RGB picture. Output: its
inner corners in pixels with their IDs, which mark the same physical corner in every picture, also when a part of the
board is hidden. Run `python -m src.camera.board` after changing the settings: it writes the printable A4 page
config/calibration/charuco_board_A4.pdf at actual size.
"""

import cv2
import numpy as np

from src.utils.config import load
from src.utils.paths import CONFIG_DIR

PDF_PATH = CONFIG_DIR / "calibration/charuco_board_A4.pdf"
PIXELS_PER_MM = 24  # Printing raster; every edge of the board falls on a whole pixel.
A4_MM = 210, 297
CUT_MARGIN_MM = 4  # White border left around the squares when the board is cut out.
MIN_MARKER_PX = 14.0  # Mean marker side below which its corners are unreliable.
MIN_CORNERS = 5  # Fewer corners do not fix the board's pose.


class Board:
    """The configured ChArUco board; its frame has the origin at the first square's corner, in metres."""

    def __init__(self, settings: dict):
        """Build the OpenCV board and its detector."""
        self.size = settings["squares_x"], settings["squares_y"]
        self.square_m, self.marker_m = settings["square_m"], settings["marker_m"]
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, settings["dictionary"]))
        self.charuco = cv2.aruco.CharucoBoard(self.size, self.square_m, self.marker_m, dictionary)
        self.detector = cv2.aruco.CharucoDetector(self.charuco)
        self.points = np.asarray(self.charuco.getChessboardCorners(), float)  # Corner positions by ID.


def observe_board(rgb: np.ndarray, board: Board) -> dict:
    """Return the corners (N x 2 pixels) and IDs found in a picture; `reason` is None when they are usable."""
    corners, ids, markers, _ = board.detector.detectBoard(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if corners is None:
        return dict(corners=np.empty((0, 2)), ids=np.empty(0, int), reason="No board in view")
    observation = dict(corners=corners.reshape(-1, 2).astype(float), ids=ids.ravel().astype(int), reason=None)
    marker_px = np.mean([np.linalg.norm(marker[0] - np.roll(marker[0], 1, axis=0), axis=1).mean() for marker in markers])
    if len(ids) < MIN_CORNERS:
        observation["reason"] = f"Only {len(ids)} of {len(board.points)} corners visible"
    elif marker_px < MIN_MARKER_PX:
        observation["reason"] = "The board is too far away"
    return observation


def page(settings: dict) -> np.ndarray:
    """Return the A4 page as an 8-bit picture at PIXELS_PER_MM, with the board at actual size."""
    def px(value_mm: float) -> int:
        """Return a length on the page as whole pixels."""
        return round(value_mm * PIXELS_PER_MM)

    board = Board(settings)
    image = np.full((px(A4_MM[1]), px(A4_MM[0])), 255, np.uint8)
    (columns, rows), square, marker = board.size, px(settings["square_m"] * 1000), px(settings["marker_m"] * 1000)
    width, height = columns * square, rows * square
    left, top = (image.shape[1] - width) // 2, px(50)
    image[top:top + height, left:left + width] = board.charuco.generateImage((width, height), marginSize=0)
    margin, line = px(CUT_MARGIN_MM), px(0.2)
    cv2.rectangle(image, (left - margin, top - margin), (left + width + margin, top + height + margin), 0, line)
    scale_y = top + height + px(30)
    start = (image.shape[1] - px(100)) // 2
    cv2.line(image, (start, scale_y), (start + px(100), scale_y), 0, line)
    for tick in range(0, 101, 50):
        cv2.line(image, (start + px(tick), scale_y - px(3)), (start + px(tick), scale_y + px(3)), 0, line)
    millimetres = f"{width / PIXELS_PER_MM:g} x {height / PIXELS_PER_MM:g} mm"
    for row, text in enumerate((
        f"ChArUco {columns}x{rows} | {settings['dictionary']} | square {square / PIXELS_PER_MM:g} mm, "
        f"marker {marker / PIXELS_PER_MM:g} mm | {millimetres}",
        "The line above must measure 100 mm: print at 100 % / actual size, not 'fit to page'.",
        "Cut along the thin line and glue the board flat on a rigid plate.",
        "Fixed cameras: fasten the plate to the gripper so that it cannot move. Wrist camera: lay it on the table.",
    )):
        cv2.putText(image, text, (px(15), scale_y + px(14 + 7 * row)), cv2.FONT_HERSHEY_SIMPLEX, 2.1, 0, 4, cv2.LINE_AA)
    return image


def main() -> None:
    """Write the printable page of the configured board."""
    from PIL import Image

    settings = load("camera")["board"]
    picture = Image.fromarray(page(settings)).point(lambda value: 255 if value > 127 else 0).convert("1")
    picture.save(PDF_PATH, resolution=PIXELS_PER_MM * 25.4)
    print(f"Wrote {PDF_PATH}")


if __name__ == "__main__":
    main()
