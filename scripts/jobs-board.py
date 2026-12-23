#!/usr/bin/env python3
"""Checks docs/jobs and writes the results into docs/jobs.html.

Run after a change in docs/jobs with: python3 scripts/jobs-board.py

docs/jobs/jobs.json has one entry for each job, the best lead over the larger model
first. The first job is the one at the top of the page. docs/jobs/<id>.json has every
test case. The answers of a case are in the order of the job's workers:

    {"id": "support", "credit": "...", "cases": [
      {"id": 1, "input": "...", "right": "...", "answers": [{"text": "...", "ok": true}]}]}

"example" is the case that the job's card shows, with the part of its input that fits there.
"page" is optional: the url and the link text of a page about this job.

Each job needs a larger model that was only asked. Its "gap" is the 95% interval of its
lead over the taught model in points. The page says that the taught model is ahead if the
interval does not include zero. Each card shows both scores. To add a job write its two files and run this script. The cards,
the numbers under the dots and the limits follow.
"""
import html, json, pathlib, re

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"
TIMES = 60  # The page says that the larger model has 60 times the size.
COUNT = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
esc = html.escape


def cast(job):
    """The workers that the page compares, as indexes: before, best prompt, taught and larger."""
    ws = job["workers"]
    taught = next(i for i, w in enumerate(ws) if w["how"] == "taught")
    same = [i for i, w in enumerate(ws) if w["how"] == "asked" and w["name"] == ws[taught]["name"]]
    larger = [i for i, w in enumerate(ws) if w["how"] == "asked" and w["params"] > ws[taught]["params"]]
    most = lambda some: max(some, key=lambda i: ws[i]["right"])
    return same[0], most(same), taught, most(larger)


def lead(job):
    """The lead of the taught model over the larger one in points."""
    _, _, taught, larger = cast(job)
    return 100 * (job["workers"][taught]["right"] - job["workers"][larger]["right"]) / job["tests"]


def verdict(job):
    """1 if the taught model is ahead, -1 if the larger one is and 0 if the test is too small to tell."""
    low, high = job["workers"][cast(job)[3]]["gap"]
    return -1 if low > 0 else 1 if high < 0 else 0


def read(job):
    return json.loads((DOCS / "jobs" / f"{job['id']}.json").read_text())["cases"]


def check(job, cases):
    name = job["id"]
    assert len(cases) == job["tests"], f"{name}: {len(cases)} cases and not {job['tests']}"
    assert [c["id"] for c in cases] == list(range(1, len(cases) + 1)), f"{name}: the cases are not numbered from 1"
    assert all(len(c["answers"]) == len(job["workers"]) for c in cases), f"{name}: a case misses an answer"
    taught = cast(job)[2]
    for i, w in enumerate(job["workers"]):
        right = sum(c["answers"][i]["ok"] for c in cases)
        assert right == w["right"], f"{name}, worker {i + 1}: {right} right answers and not {w['right']}"
        if w["params"] > job["workers"][taught]["params"]:
            near = interval([c["answers"][i]["ok"] - c["answers"][taught]["ok"] for c in cases])
            assert all(abs(a - b) < 0.5 for a, b in zip(near, w["gap"])), f"{name}, worker {i + 1}: gap is about {near}"
            times = w["params"] / job["workers"][taught]["params"]
            assert abs(times - TIMES) < 2, f"{name}, worker {i + 1}: {times:.0f} times the size and not {TIMES}"
    shown = cases[job["example"]["case"] - 1]
    assert set(job["example"]["in"].split("\n")) <= set(re.split(r"\n|Question: ", shown["input"])), f"{name}: the example is not in its case"
    assert shown["answers"][taught]["ok"], f"{name}: the taught model got the example wrong"


def interval(wins):
    """The 95% interval of the lead in points, when each case is 1, 0 or -1."""
    n, mean = len(wins), sum(wins) / len(wins)
    half = 1.96 * (sum((x - mean) ** 2 for x in wins) / n / n) ** 0.5
    return [round(100 * (mean - half), 2), round(100 * (mean + half), 2)]


def top(job, cases):
    """One field of dots for each model. A dot is one test case, so the fields can be compared dot by dot."""
    ws, (before, prompt, taught, larger) = job["workers"], cast(job)
    fields = [
        ("before", before, "Tiny AI before training", f"{ws[prompt]['right']} with its best prompt"),
        ("after", taught, "Same tiny AI after training", "trained for this one job"),
        ("large", larger, f"AI {TIMES} times its size", "not trained, only a prompt"),
    ]
    return "\n".join(
        f'<li class="{kind}"><b>{ws[i]["right"]}</b><span class="name">{name}</span><span class="note">{note}</span>'
        f'<div class="dots" data-marks="{"".join(str(int(c["answers"][i]["ok"])) for c in cases)}" aria-hidden="true"></div></li>'
        for kind, i, name, note in fields)


def tally(jobs):
    """What the reader gets: the passed jobs, the time to teach one and the time of an answer."""
    taught = [j["workers"][cast(j)[2]] for j in jobs]
    assert all(w["train_gpu"] == "Tesla T4" and w["seconds_gpu"] == "T4" for w in taught), "the page says that all ran on a Tesla T4"
    minutes = [w["train_minutes"] for w in taught]
    return "\n".join([
        f"<li><b>{sum(j['passed'] for j in jobs)} of {len(jobs)}</b><span>jobs passed the mark that was set before the run</span></li>",
        f"<li><b>{min(minutes):.0f} to {max(minutes):.0f} minutes</b><span>to teach it a job on one Tesla T4 with 16 GB</span></li>",
        f"<li><b>{max(w['seconds_each'] for w in taught):.2f} seconds</b><span>or less on average for an answer on that GPU and no bill for the call</span></li>",
    ])


def title(jobs):
    passed, n = sum(j["passed"] for j in jobs), len(jobs)
    marks = f"All {COUNT[n].lower()}" if passed == n else f"{COUNT[passed]} of {COUNT[n].lower()}"
    return (f'<h2 id="jobs-title">Same tiny AI. {COUNT[n]} jobs.</h2>\n'
            f'<p class="sub">It learned each job with frugl and then got new questions. {marks} passed the mark that was set before the run.</p>')


def card(job, cases):
    ws, (before, prompt, taught, larger) = job["workers"], cast(job)
    right = lambda i: ws[i]["right"]
    if verdict(job) > 0:
        low, high = sorted(abs(x) for x in ws[larger]["gap"])
        call = f"Tiny AI ahead by {lead(job):.1f} points"
        why = f"95% interval {low:.1f} to {high:.1f}. The large AI was prompted and not trained."
    else:
        call = f"{right(taught) - right(prompt)} more right after training"
        why = f"{right(taught)} and not the {right(prompt)} that it got with its best prompt."
    bars = [("", "Before training", before), ("", "With its best prompt", prompt), ("new", "After training", taught),
            ("large", "Large AI with a prompt", larger)]
    return "\n".join([
        f'<li class="job" id="job-{esc(job["id"])}">',
        f"<div><h3>{esc(job['title'])}</h3>",
        f'<div class="sample"><p class="in">{esc(job["example"]["in"])}</p><p class="out">{esc(cases[job["example"]["case"] - 1]["right"])}</p></div></div>',
        f'<div><p class="jump"><b>{right(before)}</b><span class="arrow" role="img" aria-label="to">&rarr;</span><b class="to">{right(taught)}</b>'
        f'<span class="of">of {job["tests"]} right before and after training</span></p>',
        '<ul class="bars">' + "".join(
            f'<li class="{kind}"><span>{name}</span><i style="--share: {100 * right(i) / job["tests"]:.1f}%"></i><b>{right(i)}</b></li>'
            for kind, name, i in bars) + "</ul>",
        f'<p class="call"><b>{call}</b> <span>{why}</span></p>',
        "" if job["passed"] else '<p class="missed">It missed the mark that was set before the run.</p>',
        f'<p class="links"><a href="#{esc(job["id"])}" aria-label="Read the answers: {esc(job["title"])}">Read the answers</a> '
        f'<a href="{esc(job["run_url"])}" aria-label="Run it yourself: {esc(job["title"])}">Run it yourself</a>'
        + (f' <a href="{esc(job["page"]["url"])}">{esc(job["page"]["text"])}</a>' if "page" in job else "") + "</p></div>",
        "</li>",
    ])


def files(jobs):
    return ", ".join(f'<a href="jobs/{esc(j["id"])}.json">{esc(j["title"])}</a>' for j in jobs)


def limits(jobs):
    return "\n".join(f"<li><b>{esc(j['title'])}.</b> {esc(j['limits'])}</li>" for j in jobs)


def fill(text, name, body):
    text, found = re.subn(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", lambda m: m[1] + body + "\n" + m[2], text, flags=re.S)
    assert found == 1, f"docs/jobs.html has no place for {name}"
    return text


def main():
    jobs = json.loads((DOCS / "jobs" / "jobs.json").read_text())
    cases = [read(j) for j in jobs]
    for job, some in zip(jobs, cases):
        check(job, some)
    assert [lead(j) for j in jobs] == sorted(map(lead, jobs), reverse=True), "jobs.json does not start with the best lead"
    assert verdict(jobs[0]) == 1, "the headline says that the tiny AI was ahead in the first job"
    page = DOCS / "jobs.html"
    text = page.read_text()
    for name, body in {
        "top": top(jobs[0], cases[0]),
        "tally": tally(jobs),
        "title": title(jobs),
        "jobs": "\n".join(map(card, jobs, cases)),
        "files": files(jobs),
        "limits": limits(jobs),
    }.items():
        text = fill(text, name, body)
    page.write_text(text)
    print(f"{len(jobs)} checked, results written to {page}")


if __name__ == "__main__":
    main()
