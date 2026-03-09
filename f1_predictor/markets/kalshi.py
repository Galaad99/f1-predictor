from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

from .polymarket import MarketData, OrderbookData, _rate_limiter

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class KalshiClient:
    """
    Client asynchrone pour l'API Trade v2 de Kalshi.

    Les clés API sont lues depuis le fichier `.env` si disponible.
    Les variables typiques sont :
    - KALSHI_API_KEY_ID
    - KALSHI_API_KEY_SECRET
    (pour l'instant, seules les routes publiques sont utilisées).

    Exemple
    -------
    >>> import asyncio
    >>> from f1_predictor.markets.kalshi import KalshiClient
    >>> async def main():
    ...     client = KalshiClient()
    ...     markets = await client.get_f1_markets()
    ...     print(len(markets))
    >>> asyncio.run(main())
    """

    BASE_URL: str = "https://trading-api.kalshi.com/trade-api/v2"

    def __post_init__(self) -> None:
        load_dotenv()
        self._client = httpx.AsyncClient(base_url=self.BASE_URL, timeout=10.0)

    async def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Effectue une requête HTTP avec retry exponentiel et rate limiting.
        """
        backoffs = [1.0, 2.0, 4.0]

        for attempt, delay in enumerate(backoffs, start=1):
            try:
                await _rate_limiter.wait()
                resp = await self._client.request(method, path, params=params)
                if resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"Server error {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return resp.json()
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                logger.warning(
                    "Kalshi request error (attempt %s/%s) %s %s: %s",
                    attempt,
                    len(backoffs),
                    method,
                    path,
                    exc,
                )
                if attempt == len(backoffs):
                    break
                await asyncio.sleep(delay)

        logger.error("Kalshi API indisponible pour %s %s", method, path)
        return None

    @staticmethod
    def _is_f1_market(title: str) -> bool:
        t = title.lower()
        keywords = ["f1", "formula", "grand prix", "grand-prix"]
        return any(k in t for k in keywords)

    @staticmethod
    def _extract_yes_no_from_orderbook(
        orderbook: Dict[str, Any]
    ) -> tuple[float, float]:
        """
        À partir de l'orderbook Kalshi, approxime yes/no en probas 0-1.

        Les prix Kalshi sont en cents, 1-99. On les convertit en [0,1].
        """
        yes_bids = orderbook.get("yes", {}).get("bids", [])
        no_bids = orderbook.get("no", {}).get("bids", [])

        def _best_price_cents(bids: List[List[float]]) -> float:
            if not bids:
                return 0.0
            try:
                # chaque entrée est [price, quantity]
                return float(bids[0][0])
            except (TypeError, ValueError, IndexError):
                return 0.0

        best_yes = _best_price_cents(yes_bids)
        best_no = _best_price_cents(no_bids)

        yes_price = best_yes / 100.0 if best_yes > 0 else 0.5
        no_price = best_no / 100.0 if best_no > 0 else 1.0 - yes_price

        yes_price = max(0.01, min(0.99, yes_price))
        no_price = max(0.01, min(0.99, no_price))
        return yes_price, no_price

    async def get_f1_markets(self) -> List[MarketData]:
        """
        Récupère les marchés F1 sur Kalshi (structure normalisée).

        Retourne une liste de `MarketData` avec :
        - market_id, question, end_date
        - yes_price, no_price
        - volume_24h, liquidity, spread
        """
        data = await self._request("GET", "/markets")
        if not data:
            return []

        markets_raw: List[Dict[str, Any]] = data.get("markets", [])
        results: List[MarketData] = []

        for m in markets_raw:
            title = str(m.get("title") or m.get("ticker") or "")
            if not self._is_f1_market(title):
                continue

            market_id = str(m.get("ticker") or m.get("id") or "")
            if not market_id:
                continue

            end_date = str(m.get("close_time") or m.get("expiration_time") or "")

            # Récupération approximative des prix via l'orderbook
            try:
                ob = await self.get_market_orderbook(market_id)
                yes_price = ob["best_bid"] if ob["best_bid"] > 0 else 0.5
                no_price = 1.0 - yes_price
            except Exception:
                yes_price, no_price = 0.5, 0.5

            volume_24h = float(m.get("volume_24h", 0.0) or 0.0)
            liquidity = float(m.get("liquidity", 0.0) or 0.0)

            spread = yes_price + no_price - 1.0

            results.append(
                MarketData(
                    market_id=market_id,
                    question=title,
                    end_date=end_date,
                    yes_price=yes_price,
                    no_price=no_price,
                    volume_24h=volume_24h,
                    liquidity=liquidity,
                    spread=spread,
                )
            )

        return results

    async def get_market_orderbook(self, market_id: str) -> OrderbookData:
        """
        Récupère l'orderbook d'un marché Kalshi donné.

        Utilise l'endpoint public /markets/{ticker}/orderbook.
        """
        path = f"/markets/{market_id}/orderbook"
        data = await self._request("GET", path)
        if not data:
            return OrderbookData(
                best_bid=0.0,
                best_ask=0.0,
                mid_price=0.0,
                spread=0.0,
                depth_usd=0.0,
            )

        # data["orderbook"] contient typiquement des arrays de bids YES/NO
        ob = data.get("orderbook", data)

        yes_bids = ob.get("yes", {}).get("bids", [])
        no_bids = ob.get("no", {}).get("bids", [])

        def _best_price(bids: List[List[float]]) -> float:
            if not bids:
                return 0.0
            try:
                return float(bids[0][0]) / 100.0
            except (TypeError, ValueError, IndexError):
                return 0.0

        best_yes = _best_price(yes_bids)
        best_no = _best_price(no_bids)

        # Sur un marché binaire Kalshi, un bid YES à p implique un ask NO à 1-p.
        best_bid = best_yes
        best_ask = 1.0 - best_no if best_no > 0 else max(best_yes, 0.0)

        mid_price = 0.0
        spread = 0.0
        if best_bid > 0 and best_ask > 0 and best_ask >= best_bid:
            mid_price = (best_bid + best_ask) / 2.0
            spread = best_ask - best_bid

        depth_usd = 0.0
        for bids in (yes_bids + no_bids):
            try:
                price_cents, qty = float(bids[0]), float(bids[1])
            except (TypeError, ValueError, IndexError):
                continue
            depth_usd += (price_cents / 100.0) * qty

        return OrderbookData(
            best_bid=best_bid,
            best_ask=best_ask,
            mid_price=mid_price,
            spread=spread,
            depth_usd=depth_usd,
        )

    async def close(self) -> None:
        await self._client.aclose()


