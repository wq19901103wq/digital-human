"""Only built-in scoring adapters can be selected by an instance."""
from . import jev

_ADAPTERS = {'jev_mlx': jev}


def adapter_for(mode):
    if mode == 'jev_joint_mlx':
        from .jev import joint
        return joint
    return _ADAPTERS.get(mode)
