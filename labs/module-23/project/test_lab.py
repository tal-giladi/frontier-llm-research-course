from frontierlab.labkit import load_target

lab = load_target(__file__)


def test_shared_context():
    assert lab.shared_context(47_616, 890, 80e9) == (1_680_107, 89_887_640)


def test_claim_status():
    assert lab.claim_status(744, 743.4, 0.01) == "reproduced"
    assert lab.claim_status(8, 0, 0.1) == "contradicted"
    assert lab.claim_status(1.1, None, 0.1) == "not checkable"


def test_coverage():
    rows = [("pre", "tokens", "45T"), ("pre", "lr", "2.6e-4"), ("rl", "tokens", None), ("rl", "algorithm", "GRPO")]
    assert lab.coverage(rows) == {"pre": 1.0, "rl": 0.5}
