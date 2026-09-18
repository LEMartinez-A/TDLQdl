from __future__ import annotations
from dataclasses import dataclass, field
from itertools import product
from typing import List, Tuple, Dict, Optional
import numpy as np
import quandle

def parabolic_operation(r: float,s,t):
    """Parabolic quandle operation in SL2(F): s * t"""
    [c,d] = t
    [a,b] = s
    return np.array([a,b]) @  np.array([[1+r*c*d,r*d**2],[-r*c**2,1-r*c*d]])
