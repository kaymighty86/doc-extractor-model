from __future__ import annotations
from collections import Counter
import json

class EvaluationResult:
    '''
    An evaluation result presenter class. Provides means to extract the entire metrics results as a single dictionary
    '''
    def __init__(self, document_type_correct: bool, precision: float, recall: float, f1: float, normalized_edit_distance: float, exact_match: bool):
        self.document_type_correct = document_type_correct
        self.precision = precision
        self.recall = recall
        self.f1 = f1
        self.normalized_edit_distance = normalized_edit_distance
        self.exact_match = exact_match

    def get_dict(self):
        '''
        Returns the entire evaluation report as a dictionary 
        '''
        return{
            'document_type_correct' : self.document_type_correct,
            'precision' : self.precision,
            'recall' : self.recall,
            'f1' : self.f1,
            'normalized_edit_distance' : self.normalized_edit_distance,
            'exact_match' : self.exact_match
        }


class JSONParseEvaluator:
    '''
    Schema-aware evaluator for the Donut document parsing.

    Expected schema:
    {
        "type": "...",
        "field": [
            {
                "label": "...",
                "value": "..."
            }
        ]
    }
    '''

    @staticmethod
    def normalize_text(text: str | None) -> str: # Normalization
        """
        Normalizes text before comparison.
        """

        if text is None:
            return ""

        return " ".join(str(text).strip().split()).lower()

    @classmethod
    def normalize_document(self, document: dict) -> dict:
        """
        Returns a normalized version of the document.
        """

        normalized = {
            "type": self.normalize_text(document.get("type", "")),
            "field": [],
        }

        for field in document.get("field", []):

            normalized["field"].append(
                {
                    "label": self.normalize_text(field.get("label", "")),
                    "value": self.normalize_text(field.get("value", "")),
                }
            )

        return normalized

    @staticmethod
    def edit_distance(a: str, b: str) -> int: # Edit distance

        m = len(a)
        n = len(b)

        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(m + 1):
            dp[i][0] = i

        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):

                cost = 0 if a[i - 1] == b[j - 1] else 1

                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost,
                )

        return dp[m][n]

    @classmethod
    def normalized_edit_distance(self, prediction: dict, answer: dict) -> float:
        """
        Computes normalized edit distance on canonical JSON.

        Lower is better.
        """

        pred = json.dumps(prediction, sort_keys=True, ensure_ascii=False)
        gt = json.dumps(answer, sort_keys=True, ensure_ascii=False)

        if pred == gt:
            return 0.0

        return self.edit_distance(pred, gt) / max(len(pred), len(gt), 1)

    @classmethod
    def _field_counter(self, fields: list[dict], ignore_order: bool = True) -> Counter:  # Field metrics
        """
        Converts field list into a Counter.

        Each field becomes: (label, value)
        """

        items = []

        for field in fields:

            items.append(
                (
                    self.normalize_text(field.get("label")),
                    self.normalize_text(field.get("value")),
                )
            )

        return Counter(items)

    @classmethod
    def field_metrics(self, prediction: dict, answer: dict, ignore_order: bool = True) -> tuple[float, float, float]:

        pred_counter = self._field_counter(
            prediction["field"],
            ignore_order,
        )

        gt_counter = self._field_counter(
            answer["field"],
            ignore_order,
        )

        true_positive = sum((pred_counter & gt_counter).values())

        predicted = sum(pred_counter.values())

        actual = sum(gt_counter.values())

        precision = (
            true_positive / predicted
            if predicted
            else 0.0
        )

        recall = (
            true_positive / actual
            if actual
            else 0.0
        )

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = (
                2
                * precision
                * recall
                / (precision + recall)
            )

        return precision, recall, f1

    @classmethod
    def evaluate(self, prediction: dict, answer: dict, ignore_field_order: bool = True) -> EvaluationResult: # Public evaluation

        prediction = self.normalize_document(prediction)
        answer = self.normalize_document(answer)

        precision, recall, f1 = self.field_metrics(prediction, answer, ignore_field_order)

        return EvaluationResult(
            document_type_correct=(
                prediction["type"] == answer["type"]
            ),
            precision=precision,
            recall=recall,
            f1=f1,
            normalized_edit_distance=self.normalized_edit_distance(
                prediction,
                answer,
            ),
            exact_match=prediction == answer,
        )