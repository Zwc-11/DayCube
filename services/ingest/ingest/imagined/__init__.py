"""Imagined views: what a dropped video never saw, painted by a diffusion model in the background (docs/imagined-server.md).

- ``request``: from a finished scan, the view a model paints the rest of: the camera's walk seen from the viewer's
  "Behind" stand, with the recording's own pixels where a frame saw the surface and a mask where none did;
- ``job``: the painting as a job (``api.jobs``): the GPU handed over, ``services/painter/paint.py`` run as a child,
  stopped for a dropped video;
- ``lift``: the painted pixels whose ray met the mesh written into the moment as points, and the clip.

Nothing here imports a GPU package: the model runs in its own environment (``services/painter``).
"""


class Preempted(Exception):
    """The painting was stopped to make room for a dropped video; it begins again after the scan."""
