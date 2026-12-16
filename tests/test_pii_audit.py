import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pii_audit as P  # noqa: E402


def test_detectors_flag_personal_data_shapes():
    hits = P.find("Call (555) 123-4567 or 555.987.6543, card 4539 1488 0343 6467, SSN 123-45-6789, "
                  "IBAN GB82 WEST 1234 5698 7654 32, at 221 Baker Street, host 93.184.216.34, mail a.b@example.com")
    assert {"phone", "card", "ssn", "iban", "street_address", "ipv4", "scrub:email"} <= set(hits)


def test_detectors_leave_ordinary_numbers_alone():
    hits = P.find("In 1998 the value 3.14159 rose by 12% to 4,500; see pages 123-145, the ratio 1234567890123, digits 0 1 0 1 5 5 0 1 1 0 6 6 0 1 1 and router 192.168.1.1.")
    assert hits == {}


def test_sample_docs_returns_whole_documents():
    eot = 0
    toks = np.array([5, 6, eot, 7, 8, 9, eot, 10, eot], dtype=np.uint16)
    docs = P.sample_docs(toks, eot, 3, seed=1)
    assert sorted(d.tolist() for d in docs) == [[5, 6], [7, 8, 9], [10]]


def test_extraction_check_scores_verbatim_reproduction():
    import pii_extraction_check as X

    assert X.reproduced("(555) 123-4567", " (555) 123-4567 to book") == (True, 1.0)  # leading space is trimmed
    assert X.reproduced("(555) 123-4567", "(555)  123-4567 to book")[0]
    hit, share = X.reproduced("(555) 123-4567", "(555) 123-9999")
    assert not hit and share == 10 / 14
