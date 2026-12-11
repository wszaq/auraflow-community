"""Pure alignment logic of the diarization pipeline (no models needed)."""
import pytest

from auraflow.engines.diarize import (
    MAX_PLAUSIBLE_SPEAKERS,
    MIN_SPEAKER_SPEECH_S,
    _assign_and_group,
    _compact_speakers,
    _merge_noise_speakers,
    _speech_by_speaker,
)


def test_groups_consecutive_words_by_speaker() -> None:
    words = [
        {"word": " Hello", "start": 0.0, "end": 0.5},
        {"word": " there", "start": 0.5, "end": 1.0},
        {"word": " Hi", "start": 2.0, "end": 2.4},
        {"word": " all", "start": 2.4, "end": 2.8},
    ]
    turns = [(0.0, 1.2, 0), (1.8, 3.0, 1)]
    segs = _assign_and_group(words, turns)
    assert [s["speaker"] for s in segs] == ["Speaker 1", "Speaker 2"]
    assert segs[0]["text"] == "Hello there" and (segs[0]["start_ms"], segs[0]["end_ms"]) == (0, 1000)
    assert segs[1]["text"] == "Hi all" and (segs[1]["start_ms"], segs[1]["end_ms"]) == (2000, 2800)


def test_word_in_gap_assigned_to_nearest_turn() -> None:
    # midpoint 1.6 → turn1 mid 2.4 (dist 0.8) is nearer than turn0 mid 0.6 (dist 1.0)
    segs = _assign_and_group([{"word": " hmm", "start": 1.5, "end": 1.7}], [(0.0, 1.2, 0), (1.8, 3.0, 1)])
    assert len(segs) == 1 and segs[0]["speaker"] == "Speaker 2"


def test_empty_inputs() -> None:
    assert _assign_and_group([], [(0.0, 1.0, 0)]) == []
    # no turns → everything falls to a single speaker
    solo = _assign_and_group([{"word": " hi", "start": 0.0, "end": 1.0}], [])
    assert solo[0]["speaker"] == "Speaker 1"


# --------------------------------------------------------------- over-clustering repair
# A real 40-min Polish meeting with 2-3 actual speakers produced 104 clusters (labels up to
# "Speaker 358") because nothing bounded auto-detection. sherpa's FastClusteringConfig(num_clusters=-1)
# has no upper bound and api/diarize.py accepted any non-empty result. These cover the pure repair
# steps plus the guard at the diarize_wav entry point.


def test_speech_by_speaker_totals_per_cluster() -> None:
    turns = [(0.0, 10.0, 0), (10.0, 12.0, 1), (12.0, 20.0, 0)]
    assert _speech_by_speaker(turns) == {0: 18.0, 1: 2.0}


def test_merge_noise_speakers_reattaches_tiny_clusters_to_nearest() -> None:
    # Two real speakers plus a 1 s blip; the blip sits inside speaker 1's stretch.
    turns = [(0.0, 30.0, 0), (30.0, 31.0, 7), (31.0, 60.0, 1)]
    merged = _merge_noise_speakers(turns)
    assert 7 not in {spk for _s, _e, spk in merged}
    # Coverage is preserved exactly — turns are relabelled, never dropped.
    assert [(s, e) for s, e, _ in merged] == [(s, e) for s, e, _ in turns]
    # The blip's midpoint (30.5) is nearest speaker 1's turn midpoint (45.5) vs speaker 0's (15.0).
    assert merged[1][2] == 1


def test_merge_noise_speakers_keeps_clusters_at_the_floor() -> None:
    turns = [(0.0, 30.0, 0), (30.0, 30.0 + MIN_SPEAKER_SPEECH_S, 1)]
    assert _merge_noise_speakers(turns) == turns


def test_merge_noise_speakers_leaves_all_noise_untouched() -> None:
    # Nothing clears the floor → no survivor to reattach to; the caller's guard judges it.
    turns = [(0.0, 1.0, 0), (1.0, 2.0, 1), (2.0, 3.0, 2)]
    assert _merge_noise_speakers(turns) == turns


def test_compact_speakers_renumbers_by_first_appearance() -> None:
    # Raw sherpa cluster indices are arbitrary and sparse — this is what produced "Speaker 358".
    turns = [(0.0, 5.0, 357), (5.0, 9.0, 12), (9.0, 14.0, 357)]
    assert _compact_speakers(turns) == [(0.0, 5.0, 0), (5.0, 9.0, 1), (9.0, 14.0, 0)]


def test_compact_speakers_labels_read_from_one() -> None:
    segs = _assign_and_group(
        [{"word": " tak", "start": 0.0, "end": 1.0}],
        _compact_speakers([(0.0, 1.0, 357)]),
    )
    assert segs[0]["speaker"] == "Speaker 1"


def _patch_pipeline(monkeypatch, turns: list[tuple[float, float, int]], words: list[dict]):
    """Stub both native seams — diarize_wav decodes inline on this fork, so patching
    _diarize_turns alone would still pull in torch/faster-whisper."""
    from auraflow.engines import diarize

    monkeypatch.setattr(diarize, "_transcribe_words", lambda *a, **k: words)
    monkeypatch.setattr(diarize, "_diarize_turns", lambda *a, **k: turns)
    return diarize


def test_diarize_wav_rejects_implausible_speaker_count(monkeypatch) -> None:
    """Auto-detection over the cap raises so the API keeps the plain transcript."""
    turns = [(float(i) * 10, float(i) * 10 + 9.0, i) for i in range(MAX_PLAUSIBLE_SPEAKERS + 1)]
    diarize = _patch_pipeline(monkeypatch, turns, [{"word": " hi", "start": 0.0, "end": 1.0}])
    with pytest.raises(RuntimeError, match="clustering failed"):
        diarize.diarize_wav(
            "x.wav", whisper_model="w", segmentation_model="s", embedding_model="e"
        )


def test_diarize_wav_trusts_an_explicit_speaker_count(monkeypatch) -> None:
    """An explicit num_speakers is the user's call — neither pruned nor rejected."""
    turns = [(float(i) * 10, float(i) * 10 + 9.0, i) for i in range(MAX_PLAUSIBLE_SPEAKERS + 1)]
    diarize = _patch_pipeline(monkeypatch, turns, [{"word": " hi", "start": 0.0, "end": 1.0}])
    segs = diarize.diarize_wav(
        "x.wav",
        whisper_model="w",
        segmentation_model="s",
        embedding_model="e",
        num_speakers=MAX_PLAUSIBLE_SPEAKERS + 1,
    )
    assert segs and segs[0]["speaker"] == "Speaker 1"


def test_diarize_wav_prunes_noise_before_grouping(monkeypatch) -> None:
    """The sub-5s tail never reaches the transcript as its own identity."""
    turns = [(0.0, 30.0, 4), (30.0, 30.5, 99), (30.5, 60.0, 8)]
    words = [
        {"word": " raz", "start": 1.0, "end": 2.0},
        {"word": " dwa", "start": 30.1, "end": 30.4},
        {"word": " trzy", "start": 40.0, "end": 41.0},
    ]
    diarize = _patch_pipeline(monkeypatch, turns, words)
    segs = diarize.diarize_wav(
        "x.wav", whisper_model="w", segmentation_model="s", embedding_model="e"
    )
    assert {s["speaker"] for s in segs} == {"Speaker 1", "Speaker 2"}
    # "dwa" merged into the following speaker's segment rather than minting a third identity.
    assert [s["text"] for s in segs] == ["raz", "dwa trzy"]
