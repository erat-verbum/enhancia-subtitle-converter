"""Domain errors mapped to HTTP status codes by the API layer."""


class WorkerError(Exception):
    """Base class for expected worker errors."""


class NotFoundError(WorkerError):
    """Requested job does not exist."""


class ConflictError(WorkerError):
    """Operation is invalid for the job's current state."""


class ValidationError(WorkerError):
    """Job submission or configuration is invalid."""
