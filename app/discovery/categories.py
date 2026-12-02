"""Morningstar fund categories and Yahoo stock sectors -> FolioMind asset classes (config/universe.yaml names).

Only categories FolioMind can model with its risk assumptions are scanned. Leveraged, inverse, alternative-strategy,
allocation and single-state muni funds are deliberately left out: they do not fit a long-term educational plan or
the risk model (and K-1 partnerships complicate taxes).
"""

from __future__ import annotations

CATEGORY_CLASS: dict[str, str] = {
    # US stocks
    "Large Blend": "us_equity",
    "Large Growth": "us_equity",
    "Large Value": "us_equity",
    "Mid-Cap Blend": "us_equity",
    "Mid-Cap Growth": "us_equity",
    "Mid-Cap Value": "us_equity",
    "Small Blend": "us_equity",
    "Small Growth": "us_equity",
    "Small Value": "us_equity",
    # International stocks
    "Foreign Large Blend": "international_equity",
    "Foreign Large Growth": "international_equity",
    "Foreign Large Value": "international_equity",
    "Foreign Small/Mid Blend": "international_equity",
    "Diversified Emerging Mkts": "international_equity",
    "Europe Stock": "international_equity",
    "Japan Stock": "international_equity",
    "Diversified Pacific/Asia": "international_equity",
    "World Stock": "international_equity",
    # Bonds
    "Intermediate-Term Bond": "us_bonds",
    "Intermediate Government": "us_bonds",
    "World Bond": "international_bonds",
    "Emerging Markets Bond": "international_bonds",
    "Short Government": "short_term_treasuries",
    "Short-Term Bond": "us_bonds",  # mixed government and corporate: broad bonds, not Treasuries
    "Long Government": "long_term_treasuries",
    "Corporate Bond": "corporate_bonds",
    "Long-Term Bond": "corporate_bonds",
    "High Yield Bond": "high_yield_bonds",
    "Bank Loan": "high_yield_bonds",
    "Muni National Interm": "municipal_bonds",
    "Muni National Long": "municipal_bonds",
    "Muni National Short": "municipal_bonds",
    "Inflation-Protected Bond": "inflation_protected_bonds",
    "Ultrashort Bond": "cash_equivalents",
    # Real assets
    "Real Estate": "real_estate",
    "Global Real Estate": "real_estate",
    "Commodities Broad Basket": "commodities",
    "Commodities Agriculture": "commodities",
    # Sectors
    "Technology": "technology_equity",
    "Health": "sector_equity",
    "Financial": "sector_equity",
    "Equity Energy": "sector_equity",
    "Natural Resources": "sector_equity",
    "Utilities": "sector_equity",
    "Infrastructure": "sector_equity",
    "Equity Precious Metals": "sector_equity",
}

# Sector tag for sector funds (same names as Yahoo's stock sectors), so "lean towards Healthcare" finds both.
CATEGORY_SECTOR: dict[str, str] = {
    "Technology": "Technology",
    "Health": "Healthcare",
    "Financial": "Financial Services",
    "Equity Energy": "Energy",
    "Natural Resources": "Energy",
    "Utilities": "Utilities",
    "Infrastructure": "Industrials",
    "Equity Precious Metals": "Basic Materials",
    "Real Estate": "Real Estate",
    "Global Real Estate": "Real Estate",
}

STOCK_SECTORS: tuple[str, ...] = (
    "Technology",
    "Healthcare",
    "Financial Services",
    "Consumer Cyclical",
    "Consumer Defensive",
    "Communication Services",
    "Industrials",
    "Energy",
    "Utilities",
    "Real Estate",
    "Basic Materials",
)


def stock_class(sector: str | None) -> str:
    """Technology companies keep their own class (higher volatility); every other company is a US stock."""
    return "technology_stocks" if sector == "Technology" else "us_stocks"


DESCRIPTIONS: dict[str, str] = {
    "us_stocks": "Individual US companies of every sector, found by the daily market scan",
    "sector_equity": "Sector funds (healthcare, financials, energy, utilities, infrastructure, ...)",
}
