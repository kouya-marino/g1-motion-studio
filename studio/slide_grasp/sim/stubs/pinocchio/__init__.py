"""pinocchio の代わり（PC 用）。arm_actions の slide 把持が使う関数だけ。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import g1_kin as _k


class _Rpy:
    rpyToMatrix = staticmethod(lambda r, p, y: _k.rpy_to_matrix(r, p, y))
    matrixToRpy = staticmethod(lambda R: _k.matrix_to_rpy(R))


rpy = _Rpy()
log3 = _k.log3
