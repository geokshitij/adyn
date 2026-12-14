"""AVEL: analytical velocity and depth of a landslide along its path."""
from .case import Case
from .packets import PacketModel, fit_packets, fit_xi
from .release import Release

__version__ = "0.1.0"
__all__ = ["Case", "PacketModel", "Release", "fit_packets", "fit_xi", "run"]


def run(case, packets=True, **kw):
    """Run a case file or Case: returns (mass-point result, packet result or None)."""
    c = case if isinstance(case, Case) else Case.from_file(case)
    mp = c.run_mass_point()
    pk = PacketModel(c, **kw).simulate(save_every_s=10.0) if packets else None
    return mp, pk
