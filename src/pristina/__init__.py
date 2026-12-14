"""Pristina Route Evidence Assistant: synthetic data pack, route review flag engine, evaluation set.

Everything produced by this package is SYNTHETIC. Pristina publishes no GTFS feed; the pack only
imitates the shape of the sources named in the IEEE use case (routes and schedules, GPS punctuality,
traffic counts, resident complaints, new residential zones).

Public contract:
    pristina.make_data.main(out_dir)            write the synthetic pack
    pristina.flags.compute_flags(data_dir, cfg) deterministic route review flags
    pristina.flags.flags_to_markdown(flags, d)  review memo for the planner
"""

__all__ = ["make_data", "flags", "make_eval"]
