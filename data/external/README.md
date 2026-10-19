# External data

| file | what it is | source | terms |
|---|---|---|---|
| `p48p_gram.npy` | 48x48 integral Gram matrix of the extremal even unimodular lattice P48p | Catalogue of Lattices (Nebe & Sloane); identical file shipped by [1] | mathematical data, freely published |
| `p48p_gens.npy` | three published automorphism generators (3 x 48 x 48), each satisfying A G A^T = G | as above | as above |
| `class_p48_7077.npy` | the 7,077-line class of P48p: 7,077 integer rows c with c G c^T = 6 and abs(c G c'^T) <= 2 for distinct rows | supplementary data of Yang et al. [2] | **not redistributed here**; run `python code/fetch_data.py` |

SHA-256

```
01a5d107e4424092e5300e201592aaff62804ee27eeb1d23b6e516249897d3e1  p48p_gram.npy
38671ddae7fd02d4eb4d3a8b8dadce412f244aae2e918987de6c07a1aea7077f  p48p_gens.npy
d2a5af9d30cb3cc8db675c0c480ad3e990e4e8b1b846995b31dc7aca303f7fbe  class_p48_7077.npy  (fetched)
```

[1] alexlegeartis/KissingNumbers, `verifications/improved/dim49-63-p48-caps/data/` (MIT)
[2] S. Yang et al., arXiv:2609.35051, `github.com/Oxelra-AI/Qiushi-Engine-Kissing-Number-Research`
