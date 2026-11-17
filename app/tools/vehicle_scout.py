"""Offline shortlist construction using reported exposure and the curated universe."""

from app.config import load_config
from app.schemas import AgentFinding, AgentName, CandidateInstrument, ExposureReport, Source, VehicleShortlist


def build_shortlist(exposure: ExposureReport | None) -> tuple[VehicleShortlist, list[Source]]:
    """Preserve explicit gaps; infer only the narrow reported U.S.-equity-only case."""
    gaps = list(dict.fromkeys(exposure.exposure_gaps)) if exposure else []
    if exposure is not None and not gaps:
        held_classes = {asset_class for asset_class, weight in exposure.asset_class_weights.items() if weight > 0}
        us_equity_classes = {"us_equity", "technology_equity", "technology_stocks"}
        if held_classes and held_classes <= us_equity_classes:
            gaps = ["international_equity"]
    asset_classes = load_config("universe")["asset_classes"]
    sources = [
        Source(
            name="universe", detail="config/universe.yaml: curated descriptions and indicative fees; not live quotes"
        ),
        Source(
            name="vehicle_scout",
            detail="Explicit gaps take priority; infer international equity only when all "
            "positive reported asset-class weights are U.S. equity classes",
        ),
        *(exposure.sources if exposure else []),
    ]
    candidates = []
    findings = []

    for gap in gaps:
        group = asset_classes.get(gap)
        if group is None:
            findings.append(
                AgentFinding(
                    agent=AgentName.VEHICLE_SCOUT,
                    title=f"No curated instruments for exposure gap: {gap}",
                    sources=sources,
                )
            )
            continue

        instruments = sorted(
            group["instruments"],
            key=lambda item: (item.get("expense_ratio", float("inf")), item["ticker"]),
        )
        for item in instruments:
            fee = item.get("expense_ratio")
            rationale = group["description"].rstrip(".") + "."
            if fee is not None:
                rationale += f" Indicative annual expense ratio: {fee:.2%}."
            lens = "cost and exposure"
            if gap in {"us_bonds", "international_bonds", "inflation_protected_bonds"}:
                lens = "cost and duration"
                rationale += " Duration and credit metrics are unavailable; compare those before selecting a fund."
            elif gap == "cash_equivalents":
                lens = "cost and liquidity"
                rationale += " Live spreads, volume and yield are unavailable; this is not insured cash."
            elif gap == "target_date":
                lens = "cost and glide path"
                rationale += " Match the retirement vintage; quantitative glide-path allocations are unavailable."
            elif gap == "technology_stocks":
                lens = "exposure"
                rationale += " Individual-company exposure; fund fees and diversification do not apply."
            else:
                rationale += " Tracking, liquidity and account-specific tax efficiency are not measured here."
            candidates.append(
                CandidateInstrument(
                    ticker=item["ticker"],
                    name=item["name"],
                    asset_class=gap,
                    expense_ratio=fee,
                    fills_gap=gap,
                    lens=lens,
                    rationale=rationale,
                    sources=sources,
                )
            )

    shortlist = VehicleShortlist(gaps=gaps, candidates=candidates, findings=findings)
    return shortlist, sources
