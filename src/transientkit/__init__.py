"""Per-trace measurement engine for optical mapping of voltage and calcium fluorescence."""

__version__ = "0.2.0"

from .api import TraceResult, measure_trace  # noqa: E402
from .config import EngineConfig, default_parameters, load_config, resolve_parameters  # noqa: E402
from .trace import ReferenceEvents  # noqa: E402
from .video import VideoResult, analyze_video  # noqa: E402
from .study import StudyResult, analyze_study  # noqa: E402
from .batch import BatchResult, analyze_batch, find_recordings  # noqa: E402

__all__ = [
    "BatchResult", "analyze_batch", "find_recordings", "EngineConfig", "ReferenceEvents", "StudyResult", "analyze_study", "TraceResult", "VideoResult", "analyze_video", "default_parameters",
    "load_config", "measure_trace", "resolve_parameters", "__version__",
]
