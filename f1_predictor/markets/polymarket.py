from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict

import httpx
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class MarketData(TypedDict):
    """Structure normalisée pour un marché binaire F1."""

    market_id: str
    question: str
    end_date: str
    yes_price: float
    no_price: float
    volume_24h: float
    liquidity: float
    spread: float


class OrderbookData(TypedDict):
    """Structure normalisée pour un orderbook de marché binaire."""

    best_bid: float
    best_ask: float
    mid_price: float
    spread: float
    depth_usd: float


@dataclass(slots=True)
class _RateLimiter:
    """
    Rate limiter simple : au plus 10 requêtes par seconde.

    Implémentation globale par process basée sur un délai minimal
    de 0.1 seconde entre deux requêtes.
    """

    min_interval: float = 0.1  # 10 req/s
    _lock: asyncio.Lock = asyncio.Lock()
    _last_call: float = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                await asyncio.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()


_rate_limiter = _RateLimiter()


class PolymarketClient:
    """
    Client asynchrone pour l'API CLOB v2 de Polymarket.

    Exemple
    -------
    >>> import asyncio
    >>> from f1_predictor.markets.polymarket import PolymarketClient
    >>> async def main():
    ...     client = PolymarketClient()
    ...     markets = await client.get_f1_markets()
    ...     print(len(markets))
    >>> asyncio.run(main())
    """

    BASE_URL: str = "https://clob.polymarket.com"

    def __init__(self, api_key_env_var: str = "POLYMARKET_API_KEY") -> None:
        load_dotenv()
        self._api_key_env_var = api_key_env_var
        # L'API CLOB actuelle ne nécessite pas de clé pour les données publiques,
        # mais on laisse le hook pour une future auth si besoin.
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
                    "Polymarket request error (attempt %s/%s) %s %s: %s",
                    attempt,
                    len(backoffs),
                    method,
                    path,
                    exc,
                )
                if attempt == len(backoffs):
                    break
                await asyncio.sleep(delay)

        logger.error("Polymarket API indisponible pour %s %s", method, path)
        return None

    @staticmethod
    def _is_f1_market(question: str) -> bool:
        q = question.lower()
        keywords = ["f1", "formula", "grand prix", "grand-prix"]
        return any(k in q for k in keywords)

    @staticmethod
    def _extract_yes_no_prices(market: Dict[str, Any]) -> tuple[float, float]:
        """
        Essaie d'extraire un prix YES/NO approximatif à partir du market.

        La CLOB API v2 ne fournit pas directement yes/no dans la ressource
        /markets, donc ici on peut approximer avec `last_price` si disponible.
        """
        last_price = market.get("last_price")
        if last_price is None:
            # Valeur neutre, spread maximal
            return 0.5, 0.5

        try:
            p = float(last_price)
        except (TypeError, ValueError):
            p = 0.5
        p = max(0.01, min(0.99, p))
        return p, 1.0 - p

    async def get_f1_markets(self) -> List[MarketData]:
        """
        Récupère les marchés F1 actifs sur Polymarket.

        Filtre les marchés dont le titre contient "F1", "Formula" ou
        "Grand Prix", et normalise la structure de retour.
        """
        data = await self._request("GET", "/markets")
        if not data or "data" not in data:
            return []

        markets_raw: List[Dict[str, Any]] = data["data"]
        results: List[MarketData] = []

        for m in markets_raw:
            question = str(m.get("question", ""))
            if not self._is_f1_market(question):
                continue

            if not m.get("active", False):
                continue

            market_id = str(m.get("condition_id") or m.get("id") or "")
            if not market_id:
                continue

            end_date = str(m.get("end_date_iso") or m.get("end_date") or "")

            yes_price, no_price = self._extract_yes_no_prices(m)

            volume_24h = float(m.get("volume_24h", 0.0) or 0.0)
            liquidity = float(m.get("liquidity", 0.0) or 0.0)

            spread = yes_price + no_price - 1.0

            results.append(
                MarketData(
                    market_id=market_id,
                    question=question,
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
        Récupère l'orderbook d'un marché spécifique.

        Retourne un dictionnaire normalisé contenant :
        - best_bid, best_ask, mid_price, spread, depth_usd.
        """
        # Selon la doc, la ressource d'orderbook est exposée sur /orderbook
        # avec des paramètres de requête spécifiques (peut évoluer).
        params = {"market": market_id}
        data = await self._request("GET", "/orderbook", params=params)
        if not data:
            return OrderbookData(
                best_bid=0.0,
                best_ask=0.0,
                mid_price=0.0,
                spread=0.0,
                depth_usd=0.0,
            )

        bids = data.get("bids") or []
        asks = data.get("asks") or []

        def _best(side: List[Dict[str, Any]], key: str) -> float:
            if not side:
                return 0.0
            try:
                prices = [float(lvl.get(key, 0.0)) for lvl in side]
                return max(prices) if key == "price" else float(prices[0])
            except (TypeError, ValueError):
                return 0.0

        best_bid = 0.0
        best_ask = 0.0

        if bids:
            try:
                best_bid = float(bids[0].get("price", 0.0))
            except (TypeError, ValueError):
                best_bid = 0.0

        if asks:
            try:
                best_ask = float(asks[0].get("price", 0.0))
            except (TypeError, ValueError):
                best_ask = 0.0

        mid_price = 0.0
        spread = 0.0
        if best_bid > 0 and best_ask > 0 and best_ask >= best_bid:
            mid_price = (best_bid + best_ask) / 2.0
            spread = best_ask - best_bid

        depth_usd = 0.0
        for lvl in bids + asks:
            try:
                qty = float(lvl.get("size", 0.0) or 0.0)
                price = float(lvl.get("price", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            depth_usd += qty * price

        return OrderbookData(
            best_bid=best_bid,
            best_ask=best_ask,
            mid_price=mid_price,
            spread=spread,
            depth_usd=depth_usd,
        )

    async def close(self) -> None:
        await self._client.aclose()


