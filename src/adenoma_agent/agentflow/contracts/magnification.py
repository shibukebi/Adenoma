"""Primary retrieval magnification is a single explicit planning choice."""
PRIMARY_MAGNIFICATION_POLICY = 'single_primary_magnification_v1'


def single_primary_magnification(scales):
    """Validate without selecting a default, truncating or coercing values."""
    if (not isinstance(scales, (list, tuple)) or len(scales) != 1
            or type(scales[0]) not in (int, float) or scales[0] not in (2.5, 5, 10, 20)):
        raise ValueError('Exactly one primary magnification is required: [2.5], [5], [10] or [20]')
    return float(scales[0])
