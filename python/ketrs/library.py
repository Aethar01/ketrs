"""Standard circuit builders, mirroring Rust's ``ketrs::library`` module.

>>> from ketrs.library import ghz, qft
>>> circ = ghz(4)
"""

from ketrs._ketrs import ghz, qft

__all__ = ["ghz", "qft"]
