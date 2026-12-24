from chunking.semantic import sentences, split_scored


def test_semantic_boundary_and_size():
    chunks, boundaries = split_scored(["aaaa", "bbbb", "cccc", "dddd"],
                                      [0.9, 0.5, 0.9], max_chars=20, threshold=0.7)
    assert chunks == ["aaaa bbbb", "cccc dddd"]
    assert boundaries == [{"index": 2, "similarity": 0.5, "reason": "semantic"}]
    chunks, boundaries = split_scored(["aaaa", "bbbb", "cccc"], [0.9, 0.9], 9, 0.7)
    assert chunks == ["aaaa bbbb", "cccc"]
    assert boundaries[0]["reason"] == "size"


def test_sentences_respect_limit_and_abbreviations():
    parts = sentences("Art. 12 este aplicabil. Cardul se blochează. Următorul pas.", 1200)
    assert parts == ["Art. 12 este aplicabil.", "Cardul se blochează.", "Următorul pas."]
    assert all(len(s) <= 12 for s in sentences("Un text foarte lung pentru testare.", 12))
