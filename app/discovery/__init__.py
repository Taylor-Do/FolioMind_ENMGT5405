"""Daily market discovery. Owner: Taylor Do (Nov 22).

Instead of a fixed list, FolioMind scans the whole US market once a day (Yahoo screener, server-side filters):

    stocks   every US-listed stock above a size and liquidity floor, sector by sector, scored within its sector
    funds    every US ETF and retail mutual fund in the Morningstar categories FolioMind can model (stocks, bonds,
             Treasuries, munis, high yield, commodities, real estate, sectors, target-date), cheapest large first

The result is a dated snapshot (data/cache/discovery/YYYY-MM-DD.json). `app.config.load_config("universe")` merges it
with the curated list in config/universe.yaml, so every agent sees today's opportunities through one call.

    scan.py       run the scan (network); `python -m app.discovery.scan [--record]`
    store.py      snapshots on disk, today's background scan, status for the dashboard
    universe.py   curated list + latest snapshot -> the universe every agent reads
    categories.py Morningstar category / Yahoo sector -> FolioMind asset class
"""
