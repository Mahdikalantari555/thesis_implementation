"""Expert annotation subsystem — independent from detection outputs.

An expert annotation is an *observational interpretation* recorded by an
authorized reviewer for a pixel or a field over an explicit temporal scope.
It is never derived from anomaly scores, never auto-propagated between
pixel and field entities, and never overwritten: every change appends an
immutable revision.

See openspec change ``scientific-validation-expert-review``
(``cropstress-annotation-management`` delta spec).
"""

from .store import (  # noqa: F401
    DEFAULT_CAUSES,
    DEFAULT_LABELS,
    DEFAULT_STATUSES,
    AnnotationStore,
    AnnotationValidationError,
)

__all__ = [
    "AnnotationStore",
    "AnnotationValidationError",
    "DEFAULT_LABELS",
    "DEFAULT_CAUSES",
    "DEFAULT_STATUSES",
]
