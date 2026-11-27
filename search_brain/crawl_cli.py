"""
Crawler commands for the operator, run inside the service container (docs/crawler.md):

  python -m crawl_cli add https://www.example.com/ [more links] [--scope site] [--depth 10]
                          [--pages 10000] [--focus "battery, charging"] [--label "Example"]
  python -m crawl_cli add --file links.txt         every web address in the file is a start
  python -m crawl_cli seeds                         the seeds and how far each has got
  python -m crawl_cli pause 3 | resume 3 | remove 3
  python -m crawl_cli status                        pages, sites waiting, processes and bots
  python -m crawl_cli bots --service 4 --crawler 16 [--per-day 0]
  python -m crawl_cli on | off                      crawling everywhere

The same controls are on the Crawler page (/brain/crawl/manage) and at /brain/crawl.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

import crawl_frontier
import crawler


async def _setup() -> None:
    import schema_migrations
    await schema_migrations.apply_pending()


async def _save(change: dict) -> dict:
    import billing as billing_mod
    new = crawler.clean_settings(change, await crawler.settings())
    await billing_mod.set_setting("crawl", new)
    return new


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="crawl_cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="give the bots somewhere to start")
    a.add_argument("links", nargs="*")
    a.add_argument("--file", help="a file of links, or any text with links in it ('-' reads stdin)")
    a.add_argument("--scope", default="site", choices=["page", "section", "site", "web"])
    a.add_argument("--depth", type=int, default=None, help="link hops from a starting page")
    a.add_argument("--pages", type=int, default=None, help="the most pages this seed may read")
    a.add_argument("--focus", default="", help="comma-separated words a found page must mention")
    a.add_argument("--label", default="")
    sub.add_parser("seeds")
    for name in ("pause", "resume", "remove"):
        sub.add_parser(name).add_argument("seed_id", type=int)
    sub.add_parser("status")
    b = sub.add_parser("bots", help="how many bots run")
    b.add_argument("--service", type=int, default=None, help="bots inside each search service")
    b.add_argument("--crawler", type=int, default=None, help="bots in each crawler process")
    b.add_argument("--per-day", type=int, default=None, help="pages per 24 hours, 0 for no limit")
    sub.add_parser("on")
    sub.add_parser("off")
    args = ap.parse_args(argv)

    async def run() -> None:
        await _setup()
        try:
            if args.cmd == "add":
                text = ""
                if args.file:
                    text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
                _print(await crawl_frontier.add_seed(
                    links=args.links, text=text, scope=args.scope, max_depth=args.depth,
                    max_pages=args.pages, label=args.label,
                    focus=[w.strip() for w in args.focus.split(",") if w.strip()]))
            elif args.cmd == "seeds":
                _print(await crawl_frontier.list_seeds())
            elif args.cmd in ("pause", "resume"):
                out = await crawl_frontier.set_paused(args.seed_id, args.cmd == "pause")
                if out is None:
                    raise SystemExit(f"no seed {args.seed_id}")
                _print(out)
            elif args.cmd == "remove":
                if not await crawl_frontier.remove_seed(args.seed_id):
                    raise SystemExit(f"no seed {args.seed_id}")
                print(f"removed seed {args.seed_id}")
            elif args.cmd == "status":
                _print({"settings": await crawler.settings(), **(await crawl_frontier.status())})
            elif args.cmd == "bots":
                _print(await _save({"service_bots": args.service, "crawler_bots": args.crawler,
                                    "max_pages_per_day": args.per_day}))
            else:
                _print(await _save({"enabled": args.cmd == "on"}))
        finally:
            import database
            await crawl_frontier.close()
            if database._pool is not None:
                await database._pool.close()
                database._pool = None

    try:
        asyncio.run(run())
    except (crawl_frontier.SeedError, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
