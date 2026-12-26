"""Compatibility alias for the Fast TIS Envelope public API."""
from fast_tis_envelope import __version__, envelope, directional_envelope, fields_from_leadfield, resolve_backend

__all__ = ["envelope", "directional_envelope", "fields_from_leadfield", "resolve_backend", "__version__"]
