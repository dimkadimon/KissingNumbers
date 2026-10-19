# families

Each `.npz` holds the isometries of $P_{48p}$ used for one tail size: key
`isometries`, an array of shape `(t, 48, 48)` of integer matrices $A$ with
$A G A^T = G$. `family_t3.npz` is used for $t=3$, and so on; the file for the
largest $t$ is not a prefix family, every file was optimised for its own $t$.

To check one of them exactly:

    python code/verify.py families/family_t577.npz --grown --t 577

The numbers they certify are in `results/verified.json`.
