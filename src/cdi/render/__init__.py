"""Seeded ES/EN discharge-summary renderer.

Public surface: render a flattened record into note text plus evidence spans
(with or without seeded scaffolding variation), the expected form of a field in
either language, and the two checks the renderer runs on its own output.
"""

from cdi.render.medications import medication_display
from cdi.render.model import (
    FieldInstance,
    RenderedField,
    RenderedNote,
    RenderError,
    verify_render,
)
from cdi.render.templates import (
    RenderStyle,
    expected_form,
    render_document,
    verify_critical_fields,
)

__all__ = [
    "FieldInstance",
    "RenderError",
    "RenderStyle",
    "RenderedField",
    "RenderedNote",
    "expected_form",
    "medication_display",
    "render_document",
    "verify_critical_fields",
    "verify_render",
]
