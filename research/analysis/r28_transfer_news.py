"""Post-hoc common shock exclusions. Compare same C baseline, remove announcements only."""

import pandas as pd
import r25_transfer as sim


def check():
    news = sim.NEWS
    rows = []
    try:
        for label, exclude in [
            ("omitFTX", news.id == 143),
            ("omit2022", news.signal.str.startswith("2022-")),
            ("omitCold", news.id == 1),
        ]:
            sim.NEWS = news[~exclude]
            sim.windows.cache_clear()
            for key, g in [(a, [a]) for a in sim.PRIMARY] + list(sim.PORT.items()):
                r, _ = sim.run(
                    key, g, "D", half=len(g) == 1, tag=label, dynamic=key == "Dyn"
                )
                rows.append(r)
    finally:
        sim.NEWS = news
        sim.windows.cache_clear()
    pd.DataFrame(rows).to_csv(sim.OUT / "16-news-stress.csv", index=False)


if __name__ == "__main__":
    check()
