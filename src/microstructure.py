def analyze_orderbook(orderbook):
    bids = orderbook.get('bids', [])[:20]
    asks = orderbook.get('asks', [])[:20]
    if not bids or not asks:
        return {"obi": 0.0, "whale_bid": 0, "whale_ask": 0, "spread_pct": 1.0}

    bid_vols = [b[1] for b in bids]
    ask_vols = [a[1] for a in asks]
    total_bid = sum(bid_vols)
    total_ask = sum(ask_vols)
    obi = (total_bid - total_ask) / (total_bid + total_ask + 1e-8)

    avg_bid = total_bid / len(bid_vols)
    avg_ask = total_ask / len(ask_vols)
    whale_bid = 1 if max(bid_vols) > (avg_bid * 4.5) else 0
    whale_ask = 1 if max(ask_vols) > (avg_ask * 4.5) else 0

    best_bid = bids[0][0]
    best_ask = asks[0][0]
    spread_pct = ((best_ask - best_bid) / (best_bid + 1e-8)) * 100

    return {
        "obi": round(float(obi), 3),
        "whale_bid": whale_bid,
        "whale_ask": whale_ask,
        "spread_pct": round(float(spread_pct), 4)
    }
