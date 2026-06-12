from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class IntentClassifier:

    def __init__(self):
        self.model = SentenceTransformer(
            "BAAI/bge-base-en-v1.5"
        )

        self.intent_examples = {
            "product_search": [
                "show me red dress",
                "find blue shirt",
                "nike shoes",
                "women dress",
                "red dress for women"
            ],
            "policy_query": [
                "return policy",
                "can i return product",
                "refund policy",
                "exchange item"
            ],

            "delivery_query": [
                "delivery fee",
                "shipping cost",
                "home delivery",
                "when will my order arrive"
            ],
            "size_query": [
                "size",
                "size guide",
                "what size should i wear",
                "height 175 weight 70",
                "men size chart"
            ],
            "casual_chat": [
                "hello",
                "hi",
                "how are you",
                "good morning",
                "thank you"
            ]
        }

        self.intent_vectors = {}

        for intent, examples in self.intent_examples.items():
            self.intent_vectors[intent] = self.model.encode(
                examples
            )

    def predict(self, query: str):

        query_vec = self.model.encode([query])

        best_score = -1
        best_intent = "casual_chat"

        for intent, vectors in self.intent_vectors.items():

            scores = cosine_similarity(
                query_vec,
                vectors
            )[0]

            score = np.max(scores)

            if score > best_score:
                best_score = score
                best_intent = intent

        return best_intent, float(best_score)
_default_classifier = None


def get_intent_classifier():

    global _default_classifier

    if _default_classifier is None:
        _default_classifier = IntentClassifier()

    return _default_classifier