"""Validation-only instrumentation, never changes the numerical fit or production core."""
import functools, json, pathlib, atexit, math

def install(module, path):
    original=module.fit
    counts={'total':0,'invalid':0,'nonfinite_cost':0,'exceptions':0,'invalid_examples':[]}
    path=pathlib.Path(path)
    def save():
        path.write_text(json.dumps(counts, indent=2))
    @functools.wraps(original)
    def audited(*args, **kwargs):
        counts['total']+=1
        try: result=original(*args, **kwargs)
        except Exception:
            counts['exceptions']+=1; save(); raise
        bad=not bool(result.valid); nonfinite=not math.isfinite(float(result.fval))
        counts['invalid']+=int(bad); counts['nonfinite_cost']+=int(nonfinite)
        if bad or nonfinite:
            if len(counts['invalid_examples'])<20:
                counts['invalid_examples'].append({'call':counts['total'],'fixed_signal':kwargs.get('thetaS'),'valid':bool(result.valid),'fval':str(result.fval),'values':list(map(float,result.values))})
            save()
        return result
    module.fit=audited
    atexit.register(save)
    save()
    return save
