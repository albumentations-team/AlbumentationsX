"""Synchronization for batch samplers that replace the state of a CUDA generator."""

from threading import Lock

# A single handle may be shared across different operations.
_CUDA_SAMPLE_LOCK = Lock()
