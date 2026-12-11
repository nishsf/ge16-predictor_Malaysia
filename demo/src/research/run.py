"""Research pipeline, one stage at a time or all together.

    python -m demo.src.research.run              # every stage, in order
    python -m demo.src.research.run experiments  # one stage
    python -m demo.src.research.run verify       # reload saved models and check they reproduce the stored forecast

Stages: build -> rebuild -> validate -> boundaries -> catalogue -> socioeconomic -> experiments -> explain -> studies -> disagreement -> reports -> verify
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from .. import boundary_audit, build, config as C, rebuild, stable
from . import catalogue, experiments as E, validation_report

LOG = logging.getLogger("ge16.research")


def s_build():
    made = build.run()
    LOG.info("[build] %s", f"made {len(made)} processed tables" if made else "every processed table is already there")


def s_rebuild():
    t = rebuild.run()
    LOG.info("[rebuild] %d of %d processed tables follow exactly from the raw files", t["identical"].sum(), len(t))
    if not t["identical"].all():
        raise RuntimeError(f"processed tables differ from raw:\n{t[~t['identical']].to_string()}")


def s_validate():
    d = validation_report.run()
    errors = d[d["result"] == "ERROR"]
    LOG.info("[validate] %d checks: %s", len(d), d["result"].value_counts().to_dict())
    for r in errors.itertuples():
        LOG.warning("[validate] %s: %s (%d records)", r.election, r.check, r.records)


def s_boundaries():
    LOG.info("[boundaries] %d overlaps for Sabah and Sarawak", len(boundary_audit.run()))


def s_catalogue():
    r = catalogue.run()
    LOG.info("[catalogue] %d sources, %d collected", len(r["source_registry"]), (r["source_registry"]["status"] == "collected").sum())


def s_socioeconomic():
    from . import socio_stats
    res = socio_stats.run()
    E.OUT.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        stable.save_table(v, E.OUT / f"socio_{k}.csv")
    LOG.info("[socioeconomic] %d tables", len(res))


def s_experiments():
    E.run(log=LOG.info)


def s_explain():
    from .. import backtest as B
    from . import explain
    explain.run(B.run_backtests()[1], log=LOG.info)


def s_studies():
    from .. import backtest as B
    from . import incumbency, pacts, shocks, signals, spatial
    res = {**signals.run(), **pacts.run(), **shocks.run(B.run_backtests()[1]), **spatial.run(), **incumbency.run()}
    for k, v in res.items():
        stable.save_table(v, E.OUT / f"{k}.csv")
    LOG.info("[studies] %d tables; heavy tails pass their rule: %s; signals that pass: %s", len(res),
             shocks.adopt_heavy_tails(res["shock_vote_tails"]),
             sorted(res["signals_verdict"].query("passes_rule")["signal"].unique()))


def s_disagreement():
    from . import disagreement
    disagreement.run(log=LOG.info)


def s_reports():
    from . import reports
    for p in reports.run():
        LOG.info("[reports] %s", p.relative_to(C.PROJECT_DIR))


def s_verify():
    v = E.verify()
    for r in v.itertuples():
        LOG.info("[verify] %s reproduced=%s (largest difference %.1e)", r.model_id, r.reproduced, r.max_difference)
    if not v["reproduced"].all():
        raise RuntimeError("a saved model does not reproduce the stored forecast")


STAGES = {n: f for n, f in [("build", s_build), ("rebuild", s_rebuild), ("validate", s_validate), ("boundaries", s_boundaries), ("catalogue", s_catalogue),
                            ("socioeconomic", s_socioeconomic), ("experiments", s_experiments), ("explain", s_explain), ("studies", s_studies), ("disagreement", s_disagreement),
                            ("reports", s_reports), ("verify", s_verify)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", choices=list(STAGES), help="run one stage only")
    a = ap.parse_args(argv)
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = logging.StreamHandler(sys.stdout)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[out, logging.FileHandler(C.LOG_DIR / "research.log", encoding="utf-8")])
    for name in ([a.stage] if a.stage else STAGES):
        t = time.time()
        try:
            STAGES[name]()
        except Exception:
            LOG.exception("[%s] FAILED", name)
            return 1
        LOG.info("[%s] done in %.1fs", name, time.time() - t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
