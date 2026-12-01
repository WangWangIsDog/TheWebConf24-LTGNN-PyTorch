# LTGNN-PyTorch: Reproduction and Extensions

This repository extends the PyTorch implementation of the TheWebConf'24 paper **Linear-Time Graph Neural Networks for Scalable Recommendations**.

Original paper: [ACM Digital Library](https://dl.acm.org/doi/10.1145/3589334.3645486) | [arXiv](https://arxiv.org/abs/2402.13973)

The original codebase was adapted from [LightGCN-PyTorch](https://github.com/gusye1234/LightGCN-PyTorch).

## Project Extensions

In addition to reproducing LTGNN and its LightGCN baselines, this project introduces the following extensions:

- **Scalability Analysis:** Evaluate training efficiency under different dataset sizes by introducing configurable training interaction fractions.
- **Historical Embedding Memory Overhead:** Investigate and compare the memory consumption of LightGCN-VR, LightGCN-GAS, and LTGNN.
- **Historical Embedding Staleness:** Introduce configurable EVR memory refresh intervals to investigate the trade-off between historical embedding freshness, recommendation accuracy, and training efficiency.
- **PinSAGE-Inspired Importance Sampling:** Integrate random-walk-based neighbor selection into LTGNN as an alternative to uniform neighbor sampling. Important neighbors are selected according to visit frequencies and assigned normalized importance weights. Forward propagation, backward propagation, and historical memory management are adapted accordingly.

## Datasets

- Yelp2018
- Alibaba-iFashion
- [Amazon-Large](https://drive.google.com/file/d/13pYTb6FqdfaDy3WC-Ax-ruK1q9_d0Qub/view?usp=drive_link)

To construct Amazon-Large manually, refer to Section 4.1 of the original LTGNN paper and the [Amazon Review Data](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).

## Environment Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Alternatively, using `uv`:

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Running Experiments

Navigate to the code directory:

```bash
cd code
```

### Original LTGNN

```bash
python main.py \
  --dataset=yelp2018 \
  --model=ltgnn \
  --sampling_method=uniform \
  --decay=2e-4 \
  --lr=0.0015 \
  --layer=1 \
  --seed=2020 \
  --topks="[20]" \
  --recdim=64 \
  --appnp_alpha=0.45 \
  --num_neighbors=15 \
  --device=0 \
  --epochs=11 \
  --eval_interval=1
```

For Alibaba-iFashion, replace `--dataset=yelp2018` with `--dataset=alibaba-ifashion`.

For CPU-only training, prefix the command with `CUDA_VISIBLE_DEVICES=""`.

### Baseline Models

Select the corresponding model using the `--model` argument.

| Model | Argument |
|---|---|
| LightGCN | `lgn` |
| LightGCN-NS | `lgn-ns` |
| LightGCN-VR | `lgn-vr` |
| LightGCN-GAS | `lgn-gas` |
| LTGNN | `ltgnn` |

Configure the propagation depth using `--layer`.

### Scalability Analysis

Control the fraction of training interactions:

```bash
--data_fraction=0.2
```

Experimental settings: `0.2`, `0.4`, `0.6`, `0.8`, `1.0`.

### Memory Overhead Analysis

Measure peak CPU memory consumption by prefixing the training command with:

```bash
CUDA_VISIBLE_DEVICES="" /usr/bin/time -v python main.py ...
```

Record `Maximum resident set size (kbytes)` from the output.

### Historical Embedding Staleness

Control the EVR memory refresh frequency:

```bash
--vr_update_interval=0.25
```

| Interval | EVR refresh frequency |
|---:|---|
| 0.25 | Four times per epoch |
| 0.5 | Twice per epoch |
| 1.0 | Once per epoch |
| 2.0 | Once every two epochs |

### PinSAGE-Inspired Importance Sampling

Enable importance sampling by replacing the sampling argument with:

```bash
--sampling_method=pinsage
```

The importance graph is constructed before training using random-walk visit frequencies.

| Parameter | Value |
|---|---:|
| Random walks per node | 20 |
| Walk length | 4 |
| Restart probability | 0.5 |
| Maximum important neighbors (T) | 15 |

The top-T neighborhood size is controlled by `--num_neighbors`.

The original uniform sampling remains available through `--sampling_method=uniform`.

## Extended Command-Line Arguments

| Argument | Description | Default |
|---|---|---|
| `--data_fraction` | Fraction of training interactions | `1.0` |
| `--vr_update_interval` | EVR memory refresh interval in epochs | `1.0` |
| `--sampling_method` | `uniform` or `pinsage` | `uniform` |
| `--num_neighbors` | Uniform sampling budget or top-T importance neighbors | `15` |

## References

- **LTGNN:** Zhang et al., [Linear-Time Graph Neural Networks for Scalable Recommendations](https://arxiv.org/abs/2402.13973), TheWebConf 2024.
- **PinSAGE:** Ying et al., [Graph Convolutional Neural Networks for Web-Scale Recommender Systems](https://arxiv.org/abs/1806.01973), 2018.
- **Additional LTGNN theoretical analysis:** Zhang, [Towards Efficient Graph Neural Networks for Large-Scale Recommender Systems](https://theses.lib.polyu.edu.hk/handle/200/13533), Master's Thesis, 2024.

## BibTeX

```bibtex
@inproceedings{zhang2024linear,
  title={Linear-Time Graph Neural Networks for Scalable Recommendations},
  author={Zhang, Jiahao and Xue, Rui and Fan, Wenqi and Xu, Xin and Li, Qing and Pei, Jian and Liu, Xiaorui},
  booktitle={Proceedings of the ACM on Web Conference 2024},
  pages={3533--3544},
  year={2024}
}

@article{zhang2024towards,
  title={Towards efficient graph neural networks for large-scale recommender systems},
  author={Zhang, Jiahao},
  year={2024},
  publisher={Hong Kong Polytechnic University}
}

@article{ying2018graph,
  title={Graph Convolutional Neural Networks for Web-Scale Recommender Systems},
  author={Ying, Rex and He, Ruining and Chen, Kaifeng and Eksombatchai, Pong and Hamilton, William L. and Leskovec, Jure},
  journal={arXiv preprint arXiv:1806.01973},
  year={2018},
  doi={10.48550/arXiv.1806.01973}
}
```

## Acknowledgments

This project builds upon the original LTGNN-PyTorch and LightGCN-PyTorch implementations. The importance sampling extension is inspired by PinSAGE.
