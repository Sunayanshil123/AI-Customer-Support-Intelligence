from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "support_model.joblib"

class SupportPredictor:
    def __init__(self):
        self.pipeline = joblib.load(MODEL_PATH)
        self.model_name = "TF-IDF + Logistic Regression"

    def predict(self, text: str):
        text = text.strip()
        if not text:
            return {"error": "Message cannot be empty"}

        intent = self.pipeline.predict([text])[0]
        probabilities = self.pipeline.predict_proba([text])[0]
        confidence = float(max(probabilities))

        priority_map = {
            "delivery_issue": "high",
            "damaged_product": "high",
            "payment_issue": "high",
            "refund_request": "medium",
            "cancellation": "medium",
            "product_question": "low",
        }

        action_map = {
            "delivery_issue": "Escalate to logistics/support queue",
            "damaged_product": "Create replacement or damage-review case",
            "payment_issue": "Route to payments support for verification",
            "refund_request": "Verify order and route to refunds queue",
            "cancellation": "Check fulfillment status and process cancellation",
            "product_question": "Provide product information or route to support",
        }

        negative_words = [
            "angry", "terrible", "late", "broken",
            "not arrived", "failed", "urgent"
        ]
        sentiment = (
            "negative"
            if any(word in text.lower() for word in negative_words)
            else "neutral"
        )

        return {
            "intent": intent,
            "intent_confidence": round(confidence, 4),
            "priority": priority_map.get(intent, "medium"),
            "sentiment": sentiment,
            "suggested_action": action_map.get(
                intent, "Route to customer support"
            ),
            "model": self.model_name,
        }
