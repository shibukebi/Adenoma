"""Read planning semantics without promoting them to observed evidence."""


def absence_significance(provenance=None, spec=None):
    values = [source.get('absence_significance') for source in (provenance or {}, spec or {})
              if source.get('absence_significance') is not None]
    if any(value not in ('defining', 'focal_ancillary') for value in values):
        raise ValueError('Invalid absence_significance planning value')
    if len(set(values)) > 1:
        raise ValueError('Conflicting absence_significance planning values')
    return values[0] if values else None
