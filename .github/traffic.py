"""Keep the traffic history of the repository beyond GitHub's 14 days.

Run daily by .github/workflows/traffic.yml. Reads views, clones and referring sites from the GitHub
traffic API, merges them into CSV files in the folder given as the first argument (the `traffic`
branch), and writes badge files for shields.io and a TRAFFIC.md summary.
"""
import csv
import datetime as dt
import json
import os
import sys
import urllib.request

OUT = sys.argv[1]
REPO = os.environ["REPO"]
TOKEN = os.environ["TRAFFIC_TOKEN"]


def get(path):
    req = urllib.request.Request(
        "https://api.github.com/repos/%s/traffic/%s" % (REPO, path),
        headers={"Authorization": "Bearer " + TOKEN, "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "traffic-history"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def merge(name, key):
    """Merge the last 14 days of views or clones into OUT/name.csv, one row per day."""
    path = os.path.join(OUT, name + ".csv")
    rows = {}
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f):
                rows[r["date"]] = (int(r["count"]), int(r["uniques"]))
    for d in get(key + "?per=day")[key]:
        rows[d["timestamp"][:10]] = (d["count"], d["uniques"])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "count", "uniques"])
        for day in sorted(rows):
            w.writerow([day, rows[day][0], rows[day][1]])
    return rows


def total(rows, days=None):
    today = dt.date.today()
    keep = [v for k, v in rows.items()
            if days is None or (today - dt.date.fromisoformat(k)).days < days]
    return sum(v[0] for v in keep), sum(v[1] for v in keep)


def badge(name, label, value, color, logo):
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump({"schemaVersion": 1, "label": label, "message": "{:,}".format(value), "color": color,
                   "namedLogo": logo, "logoColor": "white"}, f)


def site_badge(referrer, count):
    """A shields.io badge with the site's logo, e.g. Google 12."""
    host = referrer.lower()
    for pre in ("l.", "m.", "lm.", "www."):
        host = host[len(pre):] if host.startswith(pre) else host
    slug = {"t.co": "x", "twitter.com": "x", "x.com": "x", "youtube.com": "youtube"}.get(
        host, host.split(".")[0])
    names = {"github": "GitHub", "linkedin": "LinkedIn", "youtube": "YouTube", "x": "X", "researchgate": "ResearchGate"}
    name = referrer if "." not in referrer else names.get(slug, slug.capitalize())
    text = name.replace("-", "--").replace("_", "__").replace(" ", "%20")
    return "![%s](https://img.shields.io/badge/%s-%d-555?logo=%s&logoColor=white)" % (
        name, text, count, slug)


os.makedirs(OUT, exist_ok=True)
views = merge("views", "views")
clones = merge("clones", "clones")
refs = get("popular/referrers")
today = dt.date.today().isoformat()

path = os.path.join(OUT, "referrers.csv")
new = not os.path.exists(path)
with open(path, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["date", "referrer", "count_14d", "uniques_14d"])
    for r in refs:
        w.writerow([today, r["referrer"], r["count"], r["uniques"]])

vw, mo, tot = total(views, 7), total(views, 30), total(views)
cl = total(clones)
badge("views_week", "views this week", vw[0], "blue", "github")
badge("views_month", "views this month", mo[0], "blue", "github")
badge("views_total", "views", tot[0], "blue", "github")
badge("clones_total", "clones", cl[0], "green", "git")

lines = ["# Traffic of %s" % REPO, "",
         "Updated %s. GitHub keeps 14 days of traffic; this branch keeps the full history from the first run." % today, "",
         "| | Views | Unique visitors (summed per day) |", "|---|---|---|",
         "| Last 7 days | {:,} | {:,} |".format(*vw),
         "| Last 30 days | {:,} | {:,} |".format(*mo),
         "| Since the first record | {:,} | {:,} |".format(*tot), "",
         "Clones since the first record: {:,} ({:,} unique per day, summed).".format(*cl), "",
         "## Referring sites, last 14 days", "",
         "GitHub reports where visitors came from (the referring site), not their country.", "",
         "| Site | Views | Unique visitors |", "|---|---|---|"]
lines += ["| %s | %d | %d |" % (r["referrer"], r["count"], r["uniques"]) for r in refs] or ["| none yet | | |"]
with open(os.path.join(OUT, "TRAFFIC.md"), "w") as f:
    f.write("\n".join(lines) + "\n")

# Short section for the README (placed between the traffic markers by the workflow).
first = min(views or [today])
sec = ["| | 👀 Views | 👤 Unique visitors |", "|:--|--:|--:|",
       "| 📅 Last 7 days | **{:,}** | {:,} |".format(*vw),
       "| 🗓️ Last 30 days | **{:,}** | {:,} |".format(*mo),
       ("| 📈 Since %s | **{:,}** | {:,} |" % first).format(*tot),
       ("| 📥 Clones since %s | **{:,}** | {:,} |" % min(clones or [today])).format(*cl), "",
       "🌐 **Where visitors came from** (last 14 days): " +
       (" ".join(site_badge(r["referrer"], r["count"]) for r in refs) or "none yet"), "",
       "<sub>Updated %s from GitHub's traffic counts. GitHub reports the referring site, not the country. "
       "Daily history: [TRAFFIC.md](https://github.com/%s/blob/traffic/TRAFFIC.md).</sub>" % (today, REPO)]
with open(os.path.join(OUT, "readme_section.md"), "w") as f:
    f.write("\n".join(sec) + "\n")
print("views week %d, month %d, total %d; clones %d; %d referrers" % (vw[0], mo[0], tot[0], cl[0], len(refs)))
