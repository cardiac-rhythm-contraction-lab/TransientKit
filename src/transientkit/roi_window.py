"""Interactive ROI choice in a matplotlib window.

The window shows the reference image with the proposed ROI. The user can

* accept the proposal (Enter or "Accept"),
* switch to the full frame (F),
* draw a polygon (P, then click the vertices; Enter closes it),
* mark two electrodes (E, then click the 4 ends: electrode 1 = points 1-2,
  electrode 2 = points 3-4),
* ask for the automatic proposal of the current mode (A): the electrode
  proposal while marking electrodes or viewing an electrode ROI, otherwise the
  object mask of the reference channel,
* choose which channel's image is the reference for the object mask (C, when
  the caller gives the channels: ``RoiSources``),
* undo the last point (Backspace), reset (R), or cancel (Q / Esc).

``RoiEditor`` holds all the logic and has no GUI, so it can be driven and
tested without a display; ``RoiWindow`` only draws it and forwards events.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import roi as R

HELP = ("Enter/Accept: use the ROI shown · F: full frame · P: draw polygon · E: 4 electrode ends · "
        "A: automatic proposal · C: reference channel · Backspace: undo point · R: reset · Q/Esc: cancel")
NEEDS_REFERENCE = ("The automatic object mask needs a reference image (a transmission / bright-field channel). "
                   "Press C or 'Reference' to choose the channel to use; otherwise the full frame is used.")


@dataclass
class RoiSources:
    """What the ROI window may use besides the proposal: the channels whose image can be the reference.

    ``channels``: names of the channels with the video's frame shape; ``reference``: the channel set as
    reference (``None`` when there is none); ``object_for(name)`` returns the object mask built with that
    channel's image as reference; ``image_of(name)`` the image shown for it.
    """

    channels: list[str]
    reference: str | None
    object_for: Callable[[str], R.Roi]
    image_of: Callable[[str], np.ndarray]


@dataclass
class RoiEditor:
    image: np.ndarray
    proposal: R.Roi | None = None
    um_per_px: float | None = None
    electrode_margin_px: float = R.ELECTRODE_MARGIN_PX
    sources: RoiSources | None = None
    mode: str = "view"                      # view | polygon | electrodes
    points: list[tuple[float, float]] = field(default_factory=list)
    candidate: R.Roi | None = None
    result: R.Roi | None = None
    finished: bool = False
    message: str = ""
    reference: str | None = None
    _electrode_proposal: np.ndarray | None = None
    _electrodes_suggested: bool = False

    def __post_init__(self) -> None:
        self.image = np.asarray(self.image)
        self.candidate = self.proposal if self.proposal is not None else R.full_frame(self.shape)
        if self.sources is not None:
            self.reference = self.sources.reference
            if self.reference is None and self.candidate.type == "full_frame":
                self.message = "No reference channel, so the ROI is the full frame. " + NEEDS_REFERENCE

    def _auto_kind(self) -> str:
        """``electrodes`` while marking or viewing electrodes, else ``object``."""

        if self.mode == "electrodes" or (self.mode == "view" and self.candidate is not None
                                         and self.candidate.type == "electrodes"):
            return "electrodes"
        return "object"

    def _object_proposal(self) -> None:
        self.mode, self.points = "view", []
        if self.proposal is not None and self.proposal.type == "object" and (
                self.sources is None or self.reference == self.sources.reference):
            self.candidate, self.message = self.proposal, "Automatic object mask."
            return
        if self.sources is None or self.reference is None:
            self.candidate = self.proposal if self.proposal is not None else R.full_frame(self.shape)
            self.message = NEEDS_REFERENCE
            return
        try:
            self.candidate = self.sources.object_for(self.reference)
            self.message = f"Automatic object mask from {self.reference} ({self.candidate.method})."
        except Exception as error:  # an image without an object: say so, keep the window usable
            self.message = f"No object mask from {self.reference}: {error}"

    def _next_reference(self) -> None:
        if self.sources is None or not self.sources.channels:
            self.message = "No channel to use as reference."
            return
        names = self.sources.channels
        index = (names.index(self.reference) + 1) % len(names) if self.reference in names else 0
        self.reference = names[index]
        try:
            self.image = np.asarray(self.sources.image_of(self.reference))
        except Exception:  # keep the current image
            pass
        self._object_proposal()
        self.message = f"Reference: {self.reference}. {self.message} C: next channel."

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.image.shape[0]), int(self.image.shape[1])

    def electrode_proposal(self) -> np.ndarray | None:
        if not self._electrodes_suggested:
            self._electrode_proposal = R.suggest_electrodes(self.image)
            self._electrodes_suggested = True
        return self._electrode_proposal

    # -- events -------------------------------------------------------------------------
    def click(self, x: float | None, y: float | None) -> bool:
        """A click at image coordinates; returns whether the view changed."""

        if self.finished or x is None or y is None or self.mode == "view":
            return False
        if self.mode == "electrodes" and len(self.points) >= 4:
            self.message = "Four ends already marked: Enter to use them, Backspace to undo."
            return True
        self.points.append((float(x), float(y)))
        self._update_candidate()
        return True

    def key(self, key: str | None) -> bool:
        if self.finished or key is None:
            return False
        key = key.lower()
        if key in {"q", "escape"}:
            self.result, self.finished, self.message = None, True, "Cancelled."
        elif key == "enter":
            self._accept()
        elif key == "f":
            self.mode, self.points = "view", []
            self.candidate, self.message = R.full_frame(self.shape), "Full frame. Enter to accept."
        elif key == "p":
            self.mode, self.points, self.candidate = "polygon", [], None
            self.message = "Click the polygon vertices, then Enter."
        elif key == "e":
            self.mode, self.points, self.candidate = "electrodes", [], None
            self.message = "Click the 4 electrode ends (1-2, then 3-4), or A for the automatic proposal."
        elif key == "a":
            if self._auto_kind() == "electrodes":
                proposal = self.electrode_proposal()
                if proposal is None:
                    self.mode, self.points, self.candidate = "electrodes", [], None
                    self.message = "No automatic electrode proposal for this image; click the 4 ends."
                else:
                    self.mode = "electrodes"
                    self.points = [tuple(map(float, p)) for p in proposal]
                    self._update_candidate()
                    self.message = "Automatic electrode proposal. Enter to accept."
            else:
                self._object_proposal()
        elif key == "c":
            self._next_reference()
        elif key == "r":
            self.points = []
            self._update_candidate()
        elif key == "backspace":
            if self.points:
                self.points.pop()
            self._update_candidate()
        else:
            return False
        return True

    # -- state --------------------------------------------------------------------------
    def _update_candidate(self) -> None:
        self.candidate = None
        try:
            if self.mode == "polygon" and len(self.points) >= 3:
                self.candidate = R.polygon(self.shape, self.points)
            elif self.mode == "electrodes" and len(self.points) == 4:
                self.candidate = R.electrodes(self.shape, self.points, self.electrode_margin_px)
            self.message = ""
        except ValueError as error:
            self.message = str(error)

    def _accept(self) -> None:
        if self.mode == "polygon" and len(self.points) < 3:
            self.message = "A polygon needs at least 3 vertices."
            return
        if self.mode == "electrodes" and len(self.points) != 4:
            self.message = "Mark exactly 4 electrode ends before accepting."
            return
        if self.candidate is None:
            self.message = self.message or "Nothing to accept yet."
            return
        self.result, self.finished = self.candidate, True

    def title(self) -> str:
        method = (self.candidate.method or self.candidate.type) if self.candidate else "-"
        what = {"view": f"ROI: {method}" + (f" (reference {self.reference})" if self.reference else ""),
                "polygon": f"Polygon: {len(self.points)} vertices",
                "electrodes": f"Electrodes: {len(self.points)}/4 ends"}[self.mode]
        return f"{what}\n{self.message}" if self.message else what


class RoiWindow:  # pragma: no cover - needs a display; the logic is RoiEditor
    def __init__(self, editor: RoiEditor, title: str = "Choose the ROI"):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.editor, self.plt = editor, plt
        # matplotlib's own shortcuts (f fullscreen, p pan, r home, q quit, ...) would clash with ours.
        for name in ("fullscreen", "pan", "home", "back", "quit", "zoom", "save", "grid", "yscale", "xscale"):
            keys = plt.rcParams.get(f"keymap.{name}", [])
            plt.rcParams[f"keymap.{name}"] = [k for k in keys if k not in {"f", "p", "r", "q", "a", "c", "e", "backspace", "escape"}]
        self.fig = plt.figure(figsize=(10, 8.6))
        try:
            self.fig.canvas.manager.set_window_title(title)
        except Exception:
            pass
        self.ax = self.fig.add_axes([0.03, 0.12, 0.94, 0.80])
        self.buttons = []
        for i, (label, key) in enumerate((("Accept", "enter"), ("Full frame", "f"), ("Polygon", "p"),
                                          ("Electrodes", "e"), ("Automatic", "a"), ("Reference", "c"),
                                          ("Undo", "backspace"), ("Cancel", "q"))):
            button = Button(self.fig.add_axes([0.03 + i * 0.118, 0.02, 0.11, 0.055]), label)
            button.on_clicked(lambda _event, k=key: self._key(k))
            self.buttons.append(button)
        self.fig.canvas.mpl_connect("button_press_event", self._click)
        self.fig.canvas.mpl_connect("key_press_event", lambda event: self._key(event.key))
        self.draw()

    def _click(self, event) -> None:
        if event.inaxes is self.ax and self.editor.click(event.xdata, event.ydata):
            self.draw()

    def _key(self, key) -> None:
        if self.editor.key(key):
            if self.editor.finished:
                self.plt.close(self.fig)
            else:
                self.draw()

    def draw(self) -> None:
        e, ax = self.editor, self.ax
        ax.clear()
        image = e.image.astype(float)
        ax.imshow(image, cmap="gray", interpolation="nearest",
                  vmin=np.percentile(image, 1), vmax=np.percentile(image, 99))
        if e.candidate is not None and not e.candidate.mask.all():
            ax.contour(e.candidate.mask, levels=[0.5], colors="c", linewidths=1.0)
            if e.candidate.background is not None and e.candidate.background.any():
                ax.contour(e.candidate.background, levels=[0.5], colors="y", linewidths=0.7, linestyles="--")
        if e.points:
            pts = np.asarray(e.points)
            if e.mode == "polygon":
                closed = np.vstack([pts, pts[:1]]) if len(pts) >= 3 else pts
                ax.plot(closed[:, 0], closed[:, 1], "r-", lw=1.5)
            else:
                for i in range(0, len(pts) - 1, 2):
                    ax.plot(pts[i:i + 2, 0], pts[i:i + 2, 1], "r-", lw=2.0)
            ax.scatter(pts[:, 0], pts[:, 1], c="red", s=30, zorder=3)
            for index, point in enumerate(pts, 1):
                ax.annotate(str(index), point + 4, color="red", weight="bold")
        ax.set_title(e.title() + "\n" + HELP, fontsize=8)
        ax.set_axis_off()
        self.fig.canvas.draw_idle()

    def run(self) -> R.Roi | None:
        self.plt.show()
        return self.editor.result


def choose_roi(image: np.ndarray, proposal: R.Roi | None = None, *, um_per_px: float | None = None,
               electrode_margin_px: float = R.ELECTRODE_MARGIN_PX, title: str = "Choose the ROI",
               sources: RoiSources | None = None) -> R.Roi | None:  # pragma: no cover
    """Open the ROI window and return the accepted ROI (``None`` if cancelled)."""

    editor = RoiEditor(image, proposal, um_per_px=um_per_px, electrode_margin_px=electrode_margin_px,
                       sources=sources)
    return RoiWindow(editor, title).run()
