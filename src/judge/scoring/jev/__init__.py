"""Two-stage MLX scorer for the shared Judge interface."""


def build(settings, info):
    if 'offline_judge' in settings:
        from .adapter import LocalJudge
        return LocalJudge(settings, info)
    from .runtime import SharedJudge
    return SharedJudge(info)


def verify(data_ref, directory, record, source):
    from .training import verify as validate
    validate(data_ref, directory, record, source)
