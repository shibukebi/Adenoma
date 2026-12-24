"""Shared existing strict JSON reader."""
import json

def strict_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Invalid JSON constant: ' + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)

