"""Boundary precision, recall and F-measure with a time tolerance.

No annotated boundaries exist for the audio used in the report, so these functions are
ready for a future evaluation rather than a result. Each estimated boundary can match at
most one reference boundary, and matches are taken greedily by distance.
"""

from typing import Dict, Sequence


def boundary_f_measure(reference: Sequence[float], estimated: Sequence[float], tol: float = 0.5) -> Dict[str, float]:
    ref = sorted(float(r) for r in reference)
    est = sorted(float(e) for e in estimated)
    used = set()
    tp = 0
    for e in est:
        best, best_d = None, None
        for j, r in enumerate(ref):
            if j in used:
                continue
            d = abs(e - r)
            if d <= tol and (best_d is None or d < best_d):
                best, best_d = j, d
        if best is not None:
            used.add(best)
            tp += 1
    precision = tp / len(est) if est else 0.0
    recall = tp / len(ref) if ref else 0.0
    f = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"tp": tp, "precision": precision, "recall": recall, "f": f}
