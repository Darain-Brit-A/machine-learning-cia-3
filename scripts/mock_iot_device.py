"""Simulate a wearable posting readings to the API.

    python scripts/mock_iot_device.py                     # streams until Ctrl+C
    python scripts/mock_iot_device.py --scenario at-risk --count 30 --interval 0
    python scripts/mock_iot_device.py --no-bp             # like a wearable without a cuff
"""

import argparse
import os
import random
import sys
import time

import requests

# (age, sex, heart rate, SpO2, temperature, systolic, diastolic)
SCENARIOS = {
    "healthy": (38, 0, 72, 98.2, 36.6, 126, 84),
    "at-risk": (74, 1, 102, 95.5, 36.9, 164, 100),
    "crisis": (68, 1, 128, 89.0, 37.2, 188, 122),
}


def reading(device_id: str, scenario: str, rng: random.Random) -> dict:
    age, sex, hr, spo2, temperature, systolic, diastolic = SCENARIOS[scenario]
    return {
        "device_id": device_id,
        "age": age,
        "sex": sex,
        "heart_rate_bpm": round(rng.gauss(hr, 4), 1),
        "spo2_percent": round(min(100, rng.gauss(spo2, 0.6)), 1),
        "body_temperature_c": round(rng.gauss(temperature, 0.1), 2),
        "systolic_bp_mmhg": round(rng.gauss(systolic, 5), 1),
        "diastolic_bp_mmhg": round(rng.gauss(diastolic, 3), 1),
        "activity_level": rng.choice([0, 0, 1]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--device", default="ESP32_001")
    parser.add_argument("--scenario", choices=SCENARIOS, default="healthy")
    parser.add_argument("--count", type=int, default=0, help="0 means forever")
    parser.add_argument("--no-bp", action="store_true", help="send no blood pressure")
    parser.add_argument("--interval", type=float, default=3.0, help="seconds between readings")
    args = parser.parse_args()

    key = os.getenv("HEART_API_KEY")
    headers = {"X-API-Key": key} if key else {}
    rng = random.Random()
    sent = 0
    try:
        while not args.count or sent < args.count:
            payload = reading(args.device, args.scenario, rng)
            if args.no_bp:
                del payload["systolic_bp_mmhg"], payload["diastolic_bp_mmhg"]
            response = requests.post(f"{args.url}/predict", json=payload, headers=headers, timeout=30)
            response.raise_for_status()
            body = response.json()
            sent += 1
            print(f"#{sent} {body['message']}" + "".join(f" | {a['message']}" for a in body["alerts"]))
            if not args.count or sent < args.count:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    except requests.RequestException as error:
        print(f"Request failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
