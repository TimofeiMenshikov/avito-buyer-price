"""Recover a Services offer only when two detectors agree on the exact text."""

import numpy as np
from guard11 import guarded
from slotmix10 import presence
from intent10 import decision


def recover(d, c, q, z):
    p = guarded(d, c, q, z, "both")
    proposal = presence(d, c, q, z)
    alternative = decision(d, c, q, z, "symmetric")
    service = q.vertical.eq("Services")
    accept = service & (p == "NONE")
    choice = np.where(proposal == alternative, proposal, "NONE")
    return np.where(accept & (choice != "NONE"), choice, p)


ALL = {"recover_agree": recover}
