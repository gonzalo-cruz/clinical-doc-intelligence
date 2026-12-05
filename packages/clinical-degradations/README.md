# clinical-degradations

Seeded, replayable degradation of clinical notes for extraction benchmarks.
The package turns one clean note into seven kinds of damage while keeping
every field span, label and transform auditable:

- **lexical** — abbreviations, clinical shorthand and ES/EN code-switching;
- **negation** — negation and uncertainty cues inserted before values;
- **redundancy/conflict** — a duplicated section and a stale contradictory line;
- **layout** — table-to-flow flattening, column bleed, footnote reorder;
- **capture** — a seeded OCR confusion model, legible and severe damage tiers;
- **encoding** — mojibake and accent loss;
- **structural loss** — section drop, truncation and reorder.

The same config and document replay byte for byte, and the manifest records
every transform plus the render parameters the physical classes sampled. The
engine never changes the ground truth: labels such as `negated`, `uncertain`,
`conflict_present` and `unreadable` are added beside the text.

## Install

```bash
pip install clinical-degradations
```

## Use

```python
from clinical_degradations import (
    DegradationConfig,
    RenderedField,
    RenderedNote,
    degrade,
)

text = "Diagnósticos:\n- hipertensión arterial esencial\n"
surface = "hipertensión arterial esencial"
label = text.index(surface)
note = RenderedNote(
    document_id="example-es-1",
    language="es",
    text=text,
    fields=[
        RenderedField(
            resource_type="Condition",
            field_path="code",
            span={
                "text": surface,
                "start": label,
                "end": label + len(surface),
            },
        )
    ],
)

degraded = degrade(note, DegradationConfig(seed=20260101))
print(degraded.text)
for transform in degraded.manifest.transforms:
    print(transform.text_class, transform.kind, transform.replacement)
```

`RenderedNote` is a convenience type: any object exposing `document_id`,
`language`, `seed`, `text` and `fields` (with `resource_type`, `field_path`,
`occurrence_index` and `span`) works as input.

## Design guarantees

1. **Every edit is recorded** as a transform with class, kind, target, removed
   text, inserted text and its range in the final note.
2. **Spans move with the text**, so `text[span.start:span.end] == span.text`
   always holds after degradation. Structural loss marks removed fields absent.
3. **The seed decides**: every class draws from
   `SHA-256(class_seed:document_id:language:class)`, independent of process
   order.

Changing any table or config default changes what a fixed seed produces; treat
it as a version bump, not a tweak.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```
