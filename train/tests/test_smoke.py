import numpy as np


def test_feature_index_mirror_matches_spec():
    def index(persp_white: bool, own: bool, piece: int, sq: int) -> int:
        rel = 0 if own else 1
        s = sq if persp_white else sq ^ 56
        return rel * 384 + piece * 64 + s

    white_king_e1_from_white = index(True, True, 5, 4)
    black_king_e8_from_black = index(False, True, 5, 60)
    assert white_king_e1_from_white == black_king_e8_from_black
    assert np.all(np.array([index(True, True, 0, 0), index(False, False, 5, 0)]) < 768)
