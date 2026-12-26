"""Rule-based vital-sign alerts. Deliberately independent of the model."""


def vital_alerts(reading: dict) -> list[dict]:
    alerts: list[dict] = []

    def add(severity: str, message: str) -> None:
        alerts.append({"severity": severity, "message": message})

    hr = reading.get("heart_rate_bpm")
    if hr is not None:
        ceiling = 150 if (reading.get("activity_level") or 0) >= 2 else 120
        if hr < 40 or hr > 170:
            add("critical", f"Heart rate {hr:.0f} bpm is dangerously out of range")
        elif hr < 50:
            add("warning", f"Low heart rate: {hr:.0f} bpm")
        elif hr > ceiling:
            add("warning", f"High heart rate: {hr:.0f} bpm")

    spo2 = reading.get("spo2_percent")
    if spo2 is not None:
        if spo2 < 90:
            add("critical", f"Very low oxygen saturation: {spo2:.1f}%")
        elif spo2 < 94:
            add("warning", f"Low oxygen saturation: {spo2:.1f}%")

    systolic = reading.get("systolic_bp_mmhg")
    diastolic = reading.get("diastolic_bp_mmhg")
    if (systolic is not None and systolic > 180) or (diastolic is not None and diastolic > 120):
        add("critical", "Blood pressure in hypertensive-crisis range")
    elif systolic is not None and systolic < 90:
        add("warning", f"Low systolic pressure: {systolic:.0f} mm Hg")

    temperature = reading.get("body_temperature_c")
    if temperature is not None:
        if temperature >= 38.0:
            add("warning", f"Fever: {temperature:.1f} °C")
        elif temperature < 35.0:
            add("warning", f"Low body temperature: {temperature:.1f} °C")

    quality = reading.get("ecg_signal_quality")
    if quality is not None and quality < 50:
        add("info", "Poor ECG signal quality, check electrode contact")

    return alerts
