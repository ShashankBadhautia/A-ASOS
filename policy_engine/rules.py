def decide_policy(predicted_values):
    peak_threshold = predicted_values.mean() + predicted_values.std()

    if predicted_values.max() > peak_threshold:
        return {
            "risk" : "HIGH",
            "action" : "Reduce non-critical lighting by 20%",
            "expected_savings" : "15%",
            "explanation" : (
                "Predicted electricity demand exceeds normal range. "
                "Reducing lighting load prevents peak overload without "
                "impacting essential services."
            )
        }
    return {
        "risk" : "LOW",
        "action" : "No action required.",
        "expected_savings" : "0%",
        "explanation" : (
            "Predicted electricity demand remains within normal limits."
        )
    }