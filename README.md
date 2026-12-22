<img src="./ngpt-table1.png" width="350px"></img>

## nGPT (normalized GPT) - Pytorch

Quick implementation of <a href="https://arxiv.org/abs/2410.01131">nGPT</a>, learning entirely on the hypersphere, from NvidiaAI. The question is whether there is any loss of expressivity they swept under the rug, but I'll take it with good faith.

This type of network should also be studied in the context of continual learning and <a href="https://www.nature.com/articles/s41586-024-07711-7">loss of plasticity</a>

Adaptation to vision transformers is [here](https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/normalized_vit.py)

Update: The normalized feedforward was successfully applied for improving UTD for off-policy reinforcement learning [in a new paper](https://dojeon-ai.github.io/SimbaV2/)

## Install

```bash
$ pip install nGPT-pytorch
```

## Usage

```python
import torch
from nGPT_pytorch import nGPT

model = nGPT(
    num_tokens = 256,
    dim = 512,
    depth = 4,
    attn_norm_qk = True,
    use_slerp = False # set to True for exact geodesic SLERP residuals on the hypersphere
)

x = torch.randint(0, 256, (2, 2048))

loss = model(x, return_loss = True)
loss.backward()

logits = model(x) # (2, 2048, 256)
```

For the pure Euclidean Transformer (`eGPT`), where all projections, attention similarities (via $L_2$ self-attention), and output logits operate via Euclidean distances with `CenterNorm` and Euclidean geodesic LERP (or weighted additive) residuals:

```python
import torch
from nGPT_pytorch import eGPT

model = eGPT(
    num_tokens = 256,
    dim = 512,
    depth = 4,
    antipodal = True,  # ||x + w|| - ||x - w|| Euclidean linear (set False for centered -||x - w||)
    use_center_norm = True,
    use_lerp = True,   # set to False for LipsFormer weighted additive residuals
    tie_qk = False     # set to True for Kim et al. (2021) globally Lipschitz W_Q = W_K
)

x = torch.randint(0, 256, (2, 2048))

loss = model(x, return_loss = True)
loss.backward()

logits = model(x) # (2, 2048, 256)
```

## Test

Enwik8

```bash
$ python train.py
```

Or for the pure Euclidean Transformer:

```bash
$ python train_euclidean.py
```

## Citations

```bibtex
@inproceedings{Loshchilov2024nGPTNT,
    title   = {nGPT: Normalized Transformer with Representation Learning on the Hypersphere},
    author  = {Ilya Loshchilov and Cheng-Ping Hsieh and Simeng Sun and Boris Ginsburg},
    year    = {2024},
    url     = {https://api.semanticscholar.org/CorpusID:273026160}
}
```

```bibtex
@article{Luo2017CosineNU,
    title     = {Cosine Normalization: Using Cosine Similarity Instead of Dot Product in Neural Networks},
    author    = {Chunjie Luo and Jianfeng Zhan and Lei Wang and Qiang Yang},
    journal   = {ArXiv},
    year      = {2017},
    volume    = {abs/1702.05870},
    url       = {https://api.semanticscholar.org/CorpusID:1505432}
}
```

```bibtex
@inproceedings{Zhou2024ValueRL,
    title   = {Value Residual Learning For Alleviating Attention Concentration In Transformers},
    author  = {Zhanchao Zhou and Tianyi Wu and Zhiyun Jiang and Zhenzhong Lan},
    year    = {2024},
    url     = {https://api.semanticscholar.org/CorpusID:273532030}
}
```

```bibtex
@inproceedings{Kim2021TheLC,
    title     = {The Lipschitz Constant of Self-Attention},
    author    = {Hyunjik Kim and George Papamakarios and Andriy Mnih},
    booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
    volume    = {139},
    pages     = {5562--5571},
    year      = {2021},
    url       = {https://arxiv.org/abs/2006.04710}
}
```

```bibtex
@article{Qi2023LipsFormerIL,
    title   = {LipsFormer: Introducing Lipschitz Continuity to Vision Transformers},
    author  = {Xianbiao Qi and Jianan Wang and Yihao Chen and Yukai Shi and Lei Zhang},
    journal = {ArXiv},
    year    = {2023},
    volume  = {abs/2304.09856},
    url     = {https://arxiv.org/abs/2304.09856}
}
```
