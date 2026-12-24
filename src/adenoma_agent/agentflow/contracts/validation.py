"""Shared validation policy; L1 violations never become research warnings."""
VALIDATION_POLICY = 'minimal_validation_v2'
AUDIT_FIELDS = ('validation_mode','validation_policy','explanation_status','validation_warnings','attempt_errors','attempt_count','raw_model_output')

class L1ValidationError(ValueError):
    pass

def validation_mode(value):
    if value not in ('strict', 'research'):
        raise ValueError('validation_mode must be strict or research')
    return value


def prune_extra_fields(value, schema, path='$'):
    """Strip only schema-undefined fields; never invent required values."""
    warnings=[]
    if isinstance(value,dict) and schema.get('type')=='object':
        properties=schema.get('properties',{})
        if schema.get('additionalProperties') is False:
            for key in sorted(set(value)-set(properties)):
                warnings.append(dict(level='L2',code='extra_field_removed',path=path+'.'+key,value=value.pop(key)))
        for key,item in value.items():
            if key in properties:warnings.extend(prune_extra_fields(item,properties[key],path+'.'+key))
    elif isinstance(value,list) and schema.get('type')=='array':
        for i,item in enumerate(value):warnings.extend(prune_extra_fields(item,schema.get('items',{}),path+'[%d]'%i))
    return warnings
