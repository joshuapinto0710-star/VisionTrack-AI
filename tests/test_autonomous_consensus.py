from src.annotation.autonomous import (
    CONFLICTING_DETECTION,
    HIGH_CONFIDENCE_CONSENSUS,
    LOW_CONFIDENCE_DETECTION,
    SINGLE_MODEL_DETECTION,
    TEMPORALLY_SUPPORTED,
    generate_proposals_for_frame,
)


def test_consensus_matching() -> None:
    rf = [{"label": "car", "box": [10, 10, 30, 30], "confidence": 0.9}]
    rt = [{"label": "car", "box": [12, 12, 32, 32], "confidence": 0.85}]
    proposals, _ = generate_proposals_for_frame(
        "v.mp4", 1, 100, 100, rf, rt, confidence_threshold=0.3
    )
    assert len(proposals) == 1
    assert proposals[0].consensus_category == HIGH_CONFIDENCE_CONSENSUS
    assert proposals[0].sources == ["rf_detr", "rtdetr"]


def test_conflicting_prediction() -> None:
    rf = [{"label": "car", "box": [10, 10, 30, 30], "confidence": 0.9}]
    rt = [{"label": "truck", "box": [12, 12, 32, 32], "confidence": 0.85}]
    proposals, _ = generate_proposals_for_frame(
        "v.mp4", 1, 100, 100, rf, rt, confidence_threshold=0.3
    )
    assert any(p.consensus_category == CONFLICTING_DETECTION for p in proposals)


def test_single_model_detection() -> None:
    rf = [{"label": "person", "box": [10, 10, 20, 20], "confidence": 0.8}]
    proposals, _ = generate_proposals_for_frame(
        "v.mp4", 1, 100, 100, rf, [], confidence_threshold=0.3
    )
    assert len(proposals) == 1
    assert proposals[0].consensus_category in {SINGLE_MODEL_DETECTION, LOW_CONFIDENCE_DETECTION}


def test_temporal_support() -> None:
    rf = [{"label": "person", "box": [10, 10, 20, 20], "confidence": 0.8}]
    proposals, _ = generate_proposals_for_frame(
        "v.mp4", 1, 100, 100, rf, [], confidence_threshold=0.3, temporal_support=True
    )
    assert proposals[0].consensus_category == TEMPORALLY_SUPPORTED


def test_duplicate_suppression() -> None:
    rf = [
        {"label": "car", "box": [10, 10, 30, 30], "confidence": 0.9},
        {"label": "car", "box": [10, 10, 30, 30], "confidence": 0.8},
    ]
    proposals, _ = generate_proposals_for_frame(
        "v.mp4", 1, 100, 100, rf, [], confidence_threshold=0.3
    )
    assert len(proposals) == 1


def test_low_confidence_detection() -> None:
    rf = [{"label": "person", "box": [10, 10, 20, 20], "confidence": 0.1}]
    proposals, _ = generate_proposals_for_frame(
        "v.mp4", 1, 100, 100, rf, [], confidence_threshold=0.3
    )
    assert proposals[0].consensus_category == LOW_CONFIDENCE_DETECTION
