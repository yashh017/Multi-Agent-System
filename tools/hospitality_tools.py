"""Tools for the Hospitality Agent (hotels, dining, and stateful mock reservations)."""

from __future__ import annotations

import copy
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "hotels.json"


def _load_hospitality_data() -> dict[str, Any]:
    with DATA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


class HospitalityToolset:
    """Mock hospitality search & stateful booking system scoped to a session."""

    def __init__(self, seed_data: dict[str, Any] | None = None) -> None:
        self._seed = copy.deepcopy(seed_data) if seed_data is not None else _load_hospitality_data()
        self.reset()

    def reset(self) -> None:
        """Reset inventory and clear all session reservations."""
        fresh = copy.deepcopy(self._seed)
        self.hotels: list[dict[str, Any]] = fresh["hotels"]
        self.dining: list[dict[str, Any]] = fresh["dining"]
        self.reservations: dict[str, dict[str, Any]] = {}

    def _find_hotel(self, hotel_id: str) -> dict[str, Any] | None:
        needle = hotel_id.strip().upper()
        for hotel in self.hotels:
            if hotel["id"].upper() == needle or hotel["name"].upper() == needle:
                return hotel
        return None

    def search_hotels(
        self,
        city: str,
        check_in: str = "",
        max_price: float = 0.0,
        min_rating: float = 0.0,
    ) -> dict[str, Any]:
        """Search available hotels by city, budget, and minimum guest rating.

        Args:
            city: Destination city (e.g. 'Tokyo', 'Paris', 'New York', 'London', 'Bengaluru').
            check_in: Optional check-in date string (YYYY-MM-DD).
            max_price: Optional maximum nightly rate in USD (0 means no limit).
            min_rating: Optional minimum guest rating out of 5.0 (0 means no limit).
        """
        city_lower = city.strip().lower()
        results: list[dict[str, Any]] = []
        for hotel in self.hotels:
            if city_lower and city_lower not in hotel["city"].lower():
                continue
            if min_rating > 0 and hotel["rating"] < min_rating:
                continue
            matching_rooms = {
                room_type: info
                for room_type, info in hotel["rooms"].items()
                if info["available"] > 0
                and (max_price <= 0 or info["price_per_night"] <= max_price)
            }
            if not matching_rooms:
                continue
            lowest_price = min(r["price_per_night"] for r in matching_rooms.values())
            results.append(
                {
                    "id": hotel["id"],
                    "name": hotel["name"],
                    "city": hotel["city"],
                    "neighborhood": hotel["neighborhood"],
                    "rating": hotel["rating"],
                    "starting_price_usd": lowest_price,
                    "amenities": hotel["amenities"],
                    "matching_rooms": matching_rooms,
                }
            )
        results.sort(key=lambda h: (-h["rating"], h["starting_price_usd"]))
        return {
            "city": city,
            "check_in": check_in or "flexible",
            "match_count": len(results),
            "hotels": results,
            "available_cities": sorted({h["city"] for h in self.hotels}) if not results else [],
        }

    def check_room_availability(self, hotel_id: str, room_type: str = "") -> dict[str, Any]:
        """Check live mock room availability and nightly rates for a hotel.

        Args:
            hotel_id: Hotel identifier (e.g. 'HTL-TYO-01') or exact hotel name.
            room_type: Optional room category filter (e.g. 'Standard', 'Deluxe', 'Suite').
        """
        hotel = self._find_hotel(hotel_id)
        if hotel is None:
            return {"found": False, "error": f"Hotel '{hotel_id}' not found."}
        rooms = hotel["rooms"]
        if room_type:
            matched = {
                k: v for k, v in rooms.items() if k.lower() == room_type.strip().lower()
            }
            rooms = matched
        return {
            "found": True,
            "hotel_id": hotel["id"],
            "hotel_name": hotel["name"],
            "city": hotel["city"],
            "rooms": rooms,
        }

    def create_reservation(
        self,
        hotel_id: str,
        guest_name: str,
        check_in: str,
        nights: int,
        room_type: str = "Deluxe",
    ) -> dict[str, Any]:
        """Create a mock hotel reservation and decrement available room inventory.

        Args:
            hotel_id: Hotel identifier (e.g. 'HTL-TYO-01').
            guest_name: Full name of the primary guest.
            check_in: Check-in date (YYYY-MM-DD).
            nights: Number of nights to stay (must be >= 1).
            room_type: Room category ('Standard', 'Deluxe', or 'Suite').
        """
        if nights < 1:
            return {"created": False, "error": "Number of nights must be at least 1."}
        if not guest_name.strip():
            return {"created": False, "error": "Guest name is required."}

        hotel = self._find_hotel(hotel_id)
        if hotel is None:
            return {"created": False, "error": f"Hotel '{hotel_id}' not found."}

        canonical_room = next(
            (k for k in hotel["rooms"] if k.lower() == room_type.strip().lower()),
            None,
        )
        if canonical_room is None:
            return {
                "created": False,
                "error": f"Room type '{room_type}' unavailable at {hotel['name']}. "
                f"Options: {list(hotel['rooms'].keys())}",
            }

        room_info = hotel["rooms"][canonical_room]
        if room_info["available"] <= 0:
            return {
                "created": False,
                "error": f"No {canonical_room} rooms left at {hotel['name']}.",
            }

        room_info["available"] -= 1
        booking_id = f"RES-{uuid.uuid4().hex[:6].upper()}"
        total_price = int(room_info["price_per_night"]) * int(nights)
        record = {
            "booking_id": booking_id,
            "status": "CONFIRMED",
            "hotel_id": hotel["id"],
            "hotel_name": hotel["name"],
            "city": hotel["city"],
            "guest_name": guest_name.strip(),
            "check_in": check_in.strip(),
            "nights": int(nights),
            "room_type": canonical_room,
            "rate_per_night_usd": room_info["price_per_night"],
            "total_price_usd": total_price,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.reservations[booking_id] = record
        return {"created": True, "reservation": record}

    def lookup_reservation(self, booking_id: str) -> dict[str, Any]:
        """Look up an existing reservation by booking ID.

        Args:
            booking_id: Reservation code such as 'RES-A1B2C3'.
        """
        record = self.reservations.get(booking_id.strip().upper())
        if record is None:
            return {
                "found": False,
                "error": f"No reservation found with ID '{booking_id}'.",
                "active_booking_ids": list(self.reservations.keys()),
            }
        return {"found": True, "reservation": record}

    def cancel_reservation(self, booking_id: str) -> dict[str, Any]:
        """Cancel a confirmed reservation and restore room inventory.

        Args:
            booking_id: Reservation code such as 'RES-A1B2C3'.
        """
        key = booking_id.strip().upper()
        record = self.reservations.get(key)
        if record is None:
            return {"cancelled": False, "error": f"No reservation found with ID '{booking_id}'."}
        if record["status"] == "CANCELLED":
            return {"cancelled": False, "error": f"Reservation '{key}' is already cancelled."}

        record["status"] = "CANCELLED"
        hotel = self._find_hotel(record["hotel_id"])
        if hotel and record["room_type"] in hotel["rooms"]:
            hotel["rooms"][record["room_type"]]["available"] += 1
        return {"cancelled": True, "reservation": record}

    def recommend_dining(self, city: str, cuisine: str = "", budget: str = "") -> dict[str, Any]:
        """Recommend restaurants in a destination city.

        Args:
            city: City name (e.g. 'Tokyo', 'Paris', 'New York', 'London', 'Bengaluru').
            cuisine: Optional cuisine keyword (e.g. 'ramen', 'french', 'indian').
            budget: Optional budget tier ('$', '$$', or '$$$').
        """
        city_lower = city.strip().lower()
        cuisine_lower = cuisine.strip().lower()
        budget_clean = budget.strip()
        matches = []
        for spot in self.dining:
            if city_lower and city_lower not in spot["city"].lower():
                continue
            if cuisine_lower and cuisine_lower not in spot["cuisine"].lower():
                continue
            if budget_clean and spot["budget"] != budget_clean:
                continue
            matches.append(spot)
        return {
            "city": city,
            "match_count": len(matches),
            "recommendations": matches,
        }

    def as_callables(self) -> list[Callable[..., Any]]:
        """Return the tool functions ready for Grok function-calling schemas."""
        return [
            self.search_hotels,
            self.check_room_availability,
            self.create_reservation,
            self.lookup_reservation,
            self.cancel_reservation,
            self.recommend_dining,
        ]
