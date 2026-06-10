def rerank_results(results: list, parsed: dict, top_n: int = 5) -> list:
    scored = []
    for point in results:
        p = point.payload
        score = point.score

        if len(p.get("abstract", "")) > 200:
            score += 0.03
        if p.get("salary") and p["salary"] not in ("Negotiation", "Negotigation", "N/A", ""):
            score += 0.02

        year = p.get("year", 0)
        if year >= 2024:
            score += 0.04
        elif year >= 2023:
            score += 0.02

        scored.append((score, point))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [pt for _, pt in scored[:top_n]]
